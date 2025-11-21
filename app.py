import os
import tempfile
import shutil
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
import re
import jieba
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from datetime import timedelta
import gradio as gr
import numpy as np
from PIL import Image
import io
import traceback
import warnings
import logging
import sys
import threading
import time
import signal

# 抑制警告信息
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# 抑制 OMP 警告和错误（macOS上特别重要）
os.environ['OMP_DISPLAY_ENV'] = 'FALSE'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 强制单线程，避免pthread问题
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# 抑制 multiprocessing 警告（在Windows/macOS上可能需要）
try:
    import multiprocessing
    if hasattr(multiprocessing, 'set_start_method'):
        try:
            multiprocessing.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # 如果已经设置过，忽略错误
except Exception:
    pass  # 如果multiprocessing不可用，继续

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 全局變量：緩存模型
_embedding_model_cache = None

def extract_text_from_html(file_path):
    """從HTML文件中提取文本"""
    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
        # 移除不需要的 header 內容
        for div in soup.find_all("div", class_=["pageHeader", "title", "assetGrid"]):
            div.decompose()
        # 抓取 body 中所有段落文字
        body = soup.find("body")
        if body:
            text = " ".join(p.get_text(separator=" ", strip=True) for p in body.find_all("p"))
            text = re.sub(r"\s+", "", text)  # 移除所有多餘空白
            return text
    return ""

def process_diary_files(uploaded_files):
    """處理上傳的日記文件"""
    records = []
    
    # 創建臨時目錄
    temp_dir = tempfile.mkdtemp()
    
    try:
        # 保存上傳的文件
        for file in uploaded_files:
            file_path = os.path.join(temp_dir, file.name.split('/')[-1])
            shutil.copy(file.name, file_path)
        
        # 處理每個HTML文件
        for filename in sorted(os.listdir(temp_dir)):
            if filename.endswith(".html"):
                file_path = os.path.join(temp_dir, filename)
                # 從文件名中提取日期 (格式: YYYYMMDD)
                match = re.search(r'(\d{8})(?=\.html)', filename)
                date = match.group(1) if match else None
                
                text = extract_text_from_html(file_path)
                # 切割成句子（用繁體標點符號）
                sentences = re.split(r"[，、。？！]", text)
                sentences = [s for s in sentences if s.strip() != ""]  # 移除空句
                
                for s in sentences:
                    records.append({"date": date, "text": s})
        
        # 轉為 DataFrame
        df = pd.DataFrame(records)
        df = df.dropna().sort_values("date")
        
        return df, temp_dir
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise e


def get_embedding_model(progress=None):
    """獲取或創建嵌入模型（使用緩存）"""
    global _embedding_model_cache
    
    if _embedding_model_cache is None:
        if progress is not None:
            try:
                progress(0.05, desc="正在加載向量化模型...")
            except:
                print("正在加載向量化模型...")
        else:
            print("正在加載向量化模型...")
        
        try:
            # 使用緩存目錄，避免重複下載
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "sentence_transformers")
            os.makedirs(cache_dir, exist_ok=True)
            
            print(f"模型緩存目錄: {cache_dir}")
            print("開始加載 SentenceTransformer 模型...")
            sys.stdout.flush()  # 強制刷新輸出
            
            # 設置環境變量，避免多進程問題和警告（在模型加載前設置）
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OMP_DISPLAY_ENV"] = "FALSE"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["NUMEXPR_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            
            # 禁用OMP的嵌套并行，避免pthread错误
            try:
                import ctypes
                # 尝试设置OMP最大活动级别
                libomp = None
                for lib_name in ['libomp.dylib', 'libgomp.so.1', 'libiomp5.dylib']:
                    try:
                        libomp = ctypes.CDLL(lib_name)
                        break
                    except:
                        continue
                if libomp and hasattr(libomp, 'omp_set_max_active_levels'):
                    libomp.omp_set_max_active_levels(1)
            except:
                pass  # 如果无法设置，继续
            
            # 添加進度更新線程
            loading = True
            def update_progress():
                step = 0
                messages = [
                    "正在下載模型文件...",
                    "正在加載模型權重...",
                    "正在初始化模型...",
                    "模型加載中，請稍候..."
                ]
                while loading:
                    if progress is not None:
                        try:
                            msg = messages[step % len(messages)]
                            progress(0.05 + (step % 4) * 0.01, desc=msg)
                        except:
                            pass  # 如果進度更新失敗，繼續
                    step += 1
                    time.sleep(2)
            
            progress_thread = threading.Thread(target=update_progress, daemon=True)
            progress_thread.start()
            
            try:
                print("正在初始化 SentenceTransformer...")
                sys.stdout.flush()
                
                # 在macOS上，SIGALRM可能不可用，直接加载模型
                # 所有线程设置已在前面完成
                _embedding_model_cache = SentenceTransformer(
                    "paraphrase-multilingual-MiniLM-L12-v2",
                    cache_folder=cache_dir,
                    device='cpu'  # 明確使用CPU
                )
                
                loading = False
                print("模型加載成功！")
                sys.stdout.flush()
                
                if progress is not None:
                    try:
                        progress(0.1, desc="模型加載完成")
                    except:
                        pass
            except Exception as e:
                loading = False
                print(f"模型加載異常: {str(e)}")
                print(traceback.format_exc())
                sys.stdout.flush()
                raise e
            
        except MemoryError as e:
            error_msg = f"內存不足，無法加載模型: {str(e)}\n\n建議：關閉其他應用程序或使用更小的模型。"
            print(error_msg)
            print(traceback.format_exc())
            sys.stdout.flush()
            raise Exception(error_msg)
        except Exception as e:
            error_msg = f"無法加載向量化模型: {str(e)}\n\n請檢查網絡連接或稍後再試。"
            print(f"錯誤詳情: {error_msg}")
            print(traceback.format_exc())
            sys.stdout.flush()
            raise Exception(error_msg)
    
    return _embedding_model_cache

def perform_topic_modeling(df, progress=gr.Progress()):
    """執行主題建模"""
    try:
        # 與原始代碼完全一致：直接使用原句，不分詞
        texts = df["text"].astype(str).tolist()
        
        if len(texts) == 0:
            raise Exception("沒有可用的文本進行分析")
        
        print(f"開始主題建模，文本數量: {len(texts)}")
        
        progress(0.1, desc="正在加載向量化模型...")
        # 使用緩存的模型
        try:
            embedding_model = get_embedding_model(progress)
            print("向量化模型加載成功")
        except Exception as e:
            print(f"模型加載失敗: {str(e)}")
            raise
        
        progress(0.25, desc="正在建立主題模型...")
        # 建立 BERTopic 模型
        os.environ["OMP_DISPLAY_ENV"] = "FALSE"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        try:
            print("正在創建 BERTopic 模型...")
            sys.stdout.flush()
            
            # 使用原始配置，但添加单线程设置以避免崩溃
            from umap import UMAP
            
            # 與原始代碼完全一致：UMAP 參數
            # random_state=22, n_neighbors=15, n_components=5, min_dist=0.0
            # 只添加 n_jobs=1 以避免 OMP pthread 错误
            RANDOM_STATE = 22
            
            print(f"文本數量: {len(texts)}")
            sys.stdout.flush()
            
            umap_model = UMAP(
                random_state=RANDOM_STATE, 
                n_neighbors=15, 
                n_components=5, 
                min_dist=0.0,
                n_jobs=1  # 只添加此参数以避免崩溃
            )
            
            # 與原始代碼完全一致：language="multilingual", embedding_model=embedding_model
            # 只添加 umap_model 以設置 random_state 和單線程
            topic_model = BERTopic(
                language="multilingual", 
                embedding_model=embedding_model,
                umap_model=umap_model  # 使用設定了 random_state 的 UMAP
            )
            print("BERTopic 模型創建成功")
            sys.stdout.flush()
        except Exception as e:
            print(f"創建 BERTopic 模型失敗: {str(e)}")
            print(traceback.format_exc())
            raise Exception(f"無法建立主題模型: {str(e)}")
        
        progress(0.4, desc="正在進行主題分析（這可能需要一些時間）...")
        try:
            print("開始進行主題分析...")
            print(f"處理 {len(texts)} 條文本...")
            sys.stdout.flush()
            
            # 確保環境變量在分析前設置
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["NUMEXPR_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            
            print("環境變量已設置，開始執行 fit_transform...")
            sys.stdout.flush()
            
            # 使用 try-except 包裹，確保任何錯誤都被捕獲
            try:
                # 執行主題分析 - 這是最容易崩潰的地方
                print("調用 topic_model.fit_transform()...")
                sys.stdout.flush()
                
                # 在子進程中執行，避免主進程崩潰
                # 但首先嘗試直接執行
                import gc
                gc.collect()  # 清理內存
                
                # 強制設置環境變量（再次確認）
                # os 已在文件頂部導入，不需要重新導入
                old_env = {}
                for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
                    old_env[key] = os.environ.get(key)
                    os.environ[key] = '1'
                
                try:
                    # 與原始代碼完全一致：直接使用原句，不分詞
                    # topic_model.fit_transform(texts)  # 直接使用原句，不分詞
                    result = topic_model.fit_transform(texts)
                    
                    # 恢復環境變量
                    for key, value in old_env.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                except Exception as e:
                    # 恢復環境變量
                    for key, value in old_env.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                    raise e
                
                print("fit_transform 完成，處理結果...")
                sys.stdout.flush()
                
                # 與原始代碼一致：topics, probs = topic_model.fit_transform(texts)
                if isinstance(result, tuple):
                    topics, probs = result
                else:
                    topics = result
                    probs = None
                
                # 與原始代碼一致：計算主題數量
                num_topics = len(set(topics)) - 1  # -1 是離群主題
                print(f"共有 {num_topics} 個主題（-1 是離群主題）。")
                sys.stdout.flush()
            except SystemExit:
                # 如果是系統退出，重新拋出
                raise
            except BaseException as e:
                # 捕獲所有異常，包括 KeyboardInterrupt, SystemExit 等
                error_msg = f"主題分析過程中發生嚴重錯誤: {type(e).__name__}: {str(e)}"
                print(error_msg)
                print(f"文本數量: {len(texts)}")
                print(f"錯誤詳情: {traceback.format_exc()}")
                sys.stdout.flush()
                raise Exception(f"主題分析失敗: {type(e).__name__}: {str(e)}\n\n調試信息: 文本數量={len(texts)}")
            
        except MemoryError as e:
            print(f"內存不足: {str(e)}")
            sys.stdout.flush()
            raise Exception(f"內存不足，無法完成主題分析。請嘗試減少文件數量或文本長度。")
        except Exception as e:
            print(f"主題分析失敗: {str(e)}")
            print(traceback.format_exc())
            sys.stdout.flush()
            raise Exception(f"主題分析失敗: {str(e)}")
        
        df["topic"] = topics
        
        progress(0.6, desc="主題分析完成")
        
        return df, topic_model
    except Exception as e:
        error_msg = f"主題建模過程中發生錯誤: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        raise Exception(error_msg)

def generate_wordclouds(df, topic_model, output_dir):
    """生成所有主題的文字雲"""
    os.makedirs(output_dir, exist_ok=True)
    
    topic_info = topic_model.get_topic_info()
    wordcloud_paths = {}
    
    stopwords = {"好像", "也許", "或許", "可能", "真的", "這個", "感覺", "可以", "不是", 
                 "就是", "沒有", "但是", "因為", "所以", "然後", "還是", "什麼", "事情", "覺得",
                 "那個", "那種", "那麼", "一個", "我們"}
    
    for topic_num in topic_info["Topic"].unique():
        if topic_num == -1:
            continue  # 跳過離群主題
        
        # 取得該主題的句子
        sentences = df[df["topic"] == topic_num]["text"].tolist()
        
        # 分詞並統計詞頻
        all_words = []
        for s in sentences:
            words = jieba.cut(s, cut_all=False)
            for w in words:
                w = w.strip()
                if len(w) > 1 and w not in stopwords:
                    all_words.append(w)
        
        # 計算詞頻
        freq_dict = {}
        for w in all_words:
            freq_dict[w] = freq_dict.get(w, 0) + 1
        
        if not freq_dict:
            continue
        
        # 產生文字雲
        # 嘗試多種字體路徑（適用於不同環境）
        font_paths = [
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
            "/usr/share/fonts/truetype/arphic/uming.ttc",  # Linux (Debian/Ubuntu - Arphic Uming)
            "/usr/share/fonts/truetype/arphic/ukai.ttc",  # Linux (Debian/Ubuntu - Arphic Ukai)
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux (Debian/Ubuntu - Noto Sans CJK)
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",  # Linux (Other - Noto Sans CJK)
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",  # Linux (Arch/Other)
        ]
        
        wordcloud = None
        for font_path in font_paths:
            try:
                if os.path.exists(font_path):
                    wordcloud = WordCloud(
                        font_path=font_path,
                        width=800, height=400,
                        background_color="white"
                    ).generate_from_frequencies(freq_dict)
                    break
            except Exception as e:
                continue
        
        # 如果所有字體都失敗，跳過此主題
        if wordcloud is None:
            print(f"無法為主題 {topic_num} 生成詞雲（找不到合適的字體）")
            continue
        
        # 保存圖片
        if wordcloud is not None:
            img_path = os.path.join(output_dir, f"topic_{topic_num}.png")
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Topic {topic_num + 1}", fontsize=16)
            plt.tight_layout()
            plt.savefig(img_path, bbox_inches="tight", dpi=100)
            plt.close()
            
            wordcloud_paths[topic_num] = img_path
    
    return wordcloud_paths

def generate_time_series_plots(df):
    """生成時間序列圖表（折線圖和熱力圖）"""
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df[df["topic"] != -1]
    
    # 參數設定
    window_size = 5
    min_count = 3
    
    # 建立時間軸與滑動視窗計算主題比例
    date_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    records = []
    
    for current_date in date_range:
        start_date = current_date - timedelta(days=window_size - 1)
        window_df = df[(df["date"] >= start_date) & (df["date"] <= current_date)]
        
        if len(window_df) < min_count:
            continue
        
        topic_counts = window_df["topic"].value_counts(normalize=True).sort_index()
        topic_dict = topic_counts.to_dict()
        topic_dict["date"] = current_date
        records.append(topic_dict)
    
    if not records:
        return None, None
    
    # 整理成 DataFrame
    df_window = pd.DataFrame(records).fillna(0).set_index("date")
    df_window = df_window.reindex(sorted(df_window.columns), axis=1)
    
    # 折線圖
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    for col in df_window.columns:
        ax1.plot(df_window.index, df_window[col], label=f"Topic {col + 1}", linewidth=2)
    ax1.set_title(f"Topic Proportions Over Time (Sliding Window = {window_size} days)", fontsize=14)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Proportion")
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(df_window) // 10)))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.15, 1))
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    
    lineplot_path = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    plt.savefig(lineplot_path.name, bbox_inches="tight", dpi=100)
    plt.close()
    
    # 熱力圖
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        df_window.T,
        cmap="YlGnBu",
        cbar_kws={'label': 'Proportion'},
        xticklabels=[d.strftime("%Y-%m-%d") for d in df_window.index],
        ax=ax2
    )
    ax2.set_title(f"Topic Proportion Dynamics (Sliding Window = {window_size} days)", fontsize=14)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Topic")
    # Update y-axis labels to start from 1
    ax2.set_yticklabels([str(int(t) + 1) for t in df_window.columns])
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    plt.tight_layout()
    
    heatmap_path = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    plt.savefig(heatmap_path.name, bbox_inches="tight", dpi=100)
    plt.close()
    
    return lineplot_path.name, heatmap_path.name

def analyze_diary(uploaded_files, progress=gr.Progress()):
    """主分析函數"""
    temp_dir = None
    wordcloud_dir = None
    
    # 在函數開始時設置環境變量，確保整個過程都使用單線程
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    
    try:
        if not uploaded_files:
            return None, None, None, None, "請先上傳日記文件！"
        
        progress(0.05, desc="正在處理日記文件...")
        try:
            df, temp_dir = process_diary_files(uploaded_files)
        except Exception as e:
            error_msg = f"處理文件時發生錯誤: {str(e)}"
            print(error_msg)
            print(traceback.format_exc())
            return None, None, None, None, error_msg
        
        if len(df) == 0:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            return None, None, None, None, "無法從文件中提取文本，請確認文件格式正確。"
        
        progress(0.15, desc=f"已提取 {len(df)} 條文本，開始主題建模...")
        try:
            df, topic_model = perform_topic_modeling(df, progress)
        except Exception as e:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            error_msg = f"主題建模失敗: {str(e)}\n\n建議：\n1. 確保上傳的文件包含足夠的文本內容\n2. 稍後再試"
            print(error_msg)
            return None, None, None, None, error_msg
        
        num_topics = len(set(df["topic"])) - (1 if -1 in df["topic"].values else 0)
        progress(0.65, desc=f"已識別 {num_topics} 個主題，正在生成詞雲圖...")
        
        # 生成詞雲圖
        try:
            wordcloud_dir = tempfile.mkdtemp()
            wordcloud_paths = generate_wordclouds(df, topic_model, wordcloud_dir)
        except Exception as e:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            if wordcloud_dir:
                shutil.rmtree(wordcloud_dir, ignore_errors=True)
            error_msg = f"生成詞雲圖時發生錯誤: {str(e)}"
            print(error_msg)
            print(traceback.format_exc())
            return None, None, None, None, error_msg
        
        if not wordcloud_paths:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            if wordcloud_dir:
                shutil.rmtree(wordcloud_dir, ignore_errors=True)
            return None, None, None, None, "無法生成詞雲圖，請確認文本內容足夠。"
        
        progress(0.85, desc="正在生成時間序列圖表...")
        try:
            lineplot_path, heatmap_path = generate_time_series_plots(df)
        except Exception as e:
            # 即使時間序列圖表失敗，也返回詞雲圖
            print(f"生成時間序列圖表時發生錯誤: {str(e)}")
            lineplot_path, heatmap_path = None, None
        
        # 清理臨時目錄
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        
        # 準備詞雲圖列表
        topic_numbers = sorted([t for t in wordcloud_paths.keys() if t != -1])
        wordcloud_images = [wordcloud_paths[t] for t in topic_numbers]
        
        result_message = f"分析完成！共識別出 {num_topics} 個主題，生成了 {len(wordcloud_images)} 個詞雲圖。"
        
        progress(1.0, desc="完成！")
        
        return wordcloud_images, lineplot_path, heatmap_path, topic_numbers, result_message
        
    except Exception as e:
        # 確保清理所有臨時文件
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        if wordcloud_dir:
            shutil.rmtree(wordcloud_dir, ignore_errors=True)
        
        error_msg = f"分析過程中發生未預期的錯誤：{str(e)}\n\n詳細錯誤信息：\n{traceback.format_exc()}"
        print(error_msg)
        return None, None, None, None, error_msg

# 自定義顏色主題 - 使用指定的色系
custom_theme = gr.themes.Soft(
    primary_hue="slate",
    secondary_hue="slate",
    neutral_hue="slate",
    spacing_size="sm",
    radius_size="md",
    font=["sans-serif", "Arial", "Microsoft JhengHei"]
)

# 應用自定義 CSS 來實現指定的色系
custom_css = """
:root {
    --primary-color: #8C736F;
    --secondary-color: #DDD0C8;
    --accent-light: #D4B8B4;
    --accent-dark: #A08887;
    --neutral-light: #ADAAA5;
    --neutral-medium: #E2C6C4;
    --neutral-dark: #B7B7BD;
    --neutral-darker: #B1ACB3;
    --success-color: #AAB8AB;
    --warning-color: #E2C6C4;
    --error-color: #8C736F;
    --info-color: #53565C;
}

/* 主要按鈕樣式 */
.gr-button-primary {
    background-color: var(--primary-color) !important;
    border-color: var(--primary-color) !important;
}

.gr-button-primary:hover {
    background-color: var(--accent-dark) !important;
    border-color: var(--accent-dark) !important;
}

/* 次要按鈕樣式 */
.gr-button-secondary {
    background-color: var(--secondary-color) !important;
    border-color: var(--neutral-light) !important;
    color: var(--info-color) !important;
}

/* 輸入框樣式 */
.gr-textbox, .gr-number-input, .gr-slider {
    border-color: var(--neutral-light) !important;
}

.gr-textbox:focus, .gr-number-input:focus {
    border-color: var(--primary-color) !important;
    box-shadow: 0 0 0 3px rgba(140, 115, 111, 0.1) !important;
}

/* 標籤和標題 */
.gr-label {
    color: var(--info-color) !important;
}

/* 卡片背景 */
.gr-box {
    background-color: var(--secondary-color) !important;
    border-color: var(--neutral-light) !important;
}

/* 進度條 */
.gr-progress {
    background-color: var(--primary-color) !important;
}

/* 標籤頁 */
.gr-tab-nav button.selected {
    border-bottom-color: var(--primary-color) !important;
    color: var(--primary-color) !important;
}

/* 圖像容器 */
.gr-image {
    border-color: var(--neutral-light) !important;
}

/* 文本區域 */
.gr-textbox textarea {
    color: var(--info-color) !important;
}

/* 整體背景 */
.gr-blocks {
    background-color: #F5F5F5 !important;
}
"""

# 創建Gradio界面
def create_interface():
    with gr.Blocks(title="日記主題分析工具", theme=custom_theme, css=custom_css) as demo:
        gr.Markdown("""
        # 日記主題分析工具
        
        歡迎使用日記主題分析工具！這個工具可以幫助您：
        - 自動識別日記中的主題
        - 生成每個主題的詞雲圖
        - 分析主題隨時間的變化趨勢
        
        **使用說明：**
        1. 上傳您的日記HTML文件（可多選）
        2. 點擊「開始分析」按鈕
        3. 等待分析完成後，查看結果
        
        **注意事項：**
        - 請確保上傳的文件是Apple日記導出的HTML格式
        - 分析過程可能需要幾分鐘時間，請不要關閉頁面
        - 如果遇到錯誤，請檢查網絡連接或稍後再試
        """)
        
        with gr.Row():
            file_input = gr.File(
                label="上傳日記文件（HTML格式）",
                file_count="multiple",
                file_types=[".html"]
            )
        
        analyze_btn = gr.Button("開始分析", variant="primary", size="lg")
        
        status_output = gr.Textbox(
            label="狀態",
            interactive=False,
            value="等待上傳文件..."
        )
        
        with gr.Tabs() as tabs:
            with gr.TabItem("詞雲圖", id="wordcloud"):
                with gr.Row():
                    prev_btn = gr.Button("← 上一個主題", size="sm")
                    topic_info = gr.Markdown("**主題 1**", elem_id="topic-info")
                    next_btn = gr.Button("下一個主題 →", size="sm")
                
                wordcloud_display = gr.Image(
                    label="主題詞雲圖",
                    type="filepath",
                    elem_id="wordcloud-img"
                )
                
                topic_index = gr.State(value=0)
                wordcloud_list = gr.State(value=[])
                topic_numbers_list = gr.State(value=[])
            
            with gr.TabItem("折線圖", id="lineplot"):
                lineplot_display = gr.Image(
                    label="主題比例時間序列",
                    type="filepath"
                )
            
            with gr.TabItem("熱力圖", id="heatmap"):
                heatmap_display = gr.Image(
                    label="主題比例熱力圖",
                    type="filepath"
                )
        
        def update_wordcloud(index, wordclouds, topic_nums):
            """更新詞雲圖顯示"""
            if not wordclouds or index < 0 or index >= len(wordclouds):
                return None, "無可用主題"
            
            topic_num = topic_nums[index] if topic_nums else index
            # Display topic number + 1
            display_num = topic_num + 1
            return wordclouds[index], f"**主題 {display_num}** ({index + 1}/{len(wordclouds)})"
        
        def next_topic(index, wordclouds, topic_nums):
            """切換到下一個主題"""
            if not wordclouds or len(wordclouds) == 0:
                return 0, None, "無可用主題"
            new_index = (index + 1) % len(wordclouds)
            img, info = update_wordcloud(new_index, wordclouds, topic_nums)
            return new_index, img, info
        
        def prev_topic(index, wordclouds, topic_nums):
            """切換到上一個主題"""
            if not wordclouds or len(wordclouds) == 0:
                return 0, None, "無可用主題"
            new_index = (index - 1 + len(wordclouds)) % len(wordclouds)
            img, info = update_wordcloud(new_index, wordclouds, topic_nums)
            return new_index, img, info
        
        def on_analyze(files):
            """分析按鈕點擊事件"""
            wordclouds, lineplot, heatmap, topic_nums, message = analyze_diary(files)
            
            results = {
                wordcloud_display: wordclouds[0] if wordclouds and len(wordclouds) > 0 else None,
                lineplot_display: lineplot,
                heatmap_display: heatmap,
                status_output: message,
                wordcloud_list: wordclouds if wordclouds else [],
                topic_numbers_list: topic_nums if topic_nums else [],
                topic_index: 0
            }
            
            if wordclouds and len(wordclouds) > 0 and topic_nums:
                results[topic_info] = f"**主題 {topic_nums[0] + 1}** (1/{len(wordclouds)})"
            else:
                results[topic_info] = "無可用主題"
            
            return results
        
        analyze_btn.click(
            fn=on_analyze,
            inputs=[file_input],
            outputs=[wordcloud_display, lineplot_display, heatmap_display, 
                    status_output, wordcloud_list, topic_numbers_list, topic_index, topic_info],
            queue=True,  # 使用隊列，避免並發請求
            show_progress="full",  # 顯示完整進度條
            api_name="analyze"  # 設置API名稱
        )
        
        next_btn.click(
            fn=next_topic,
            inputs=[topic_index, wordcloud_list, topic_numbers_list],
            outputs=[topic_index, wordcloud_display, topic_info]
        )
        
        prev_btn.click(
            fn=prev_topic,
            inputs=[topic_index, wordcloud_list, topic_numbers_list],
            outputs=[topic_index, wordcloud_display, topic_info]
        )
    
    return demo

if __name__ == "__main__":
    import sys
    import logging
    
    # 設置日誌，過濾警告
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('app_debug.log', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # 過濾掉 resource_tracker 和 OMP 的警告
    logging.getLogger('multiprocessing.resource_tracker').setLevel(logging.ERROR)
    logging.getLogger('sentence_transformers').setLevel(logging.WARNING)  # 只顯示警告以上級別
    
    logger = logging.getLogger(__name__)
    
    # 設置異常處理
    def exception_handler(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.error("未捕獲的異常:", exc_info=(exc_type, exc_value, exc_traceback))
    
    sys.excepthook = exception_handler
    
    # 設置信號處理，優雅地處理中斷
    def signal_handler(sig, frame):
        logger.info("收到中斷信號，正在關閉應用...")
        sys.exit(0)
    
    try:
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    except:
        pass  # 如果信号不可用，继续
    
    try:
        logger.info("正在啟動應用...")
        logger.info(f"Python版本: {sys.version}")
        logger.info(f"工作目錄: {os.getcwd()}")
        
        demo = create_interface()
        logger.info("Gradio 界面已創建，正在啟動服務器...")
        
        # 啟動服務器
        # 檢測是否在 Hugging Face Spaces 環境中
        is_hf_space = os.environ.get('SPACE_ID') is not None
        
        if is_hf_space:
            # Hugging Face Spaces 環境
            demo.launch(
                share=False,
                server_name="0.0.0.0",
                server_port=7860,
                show_error=True,
                inbrowser=False,
                allowed_paths=["/tmp"],
                ssl_verify=False
            )
        else:
            # 本地環境
            demo.launch(
                share=False, 
                server_name="127.0.0.1", 
                server_port=7860,
                max_threads=1,  # 避免並發問題
                show_error=True,  # 顯示詳細錯誤
                inbrowser=False  # 不自動打開瀏覽器
            )
    except KeyboardInterrupt:
        logger.info("應用被用戶中斷")
        sys.exit(0)
    except Exception as e:
        logger.error(f"應用啟動失敗: {str(e)}")
        logger.error(traceback.format_exc())
        sys.exit(1)

