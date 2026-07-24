# -*- coding: utf-8 -*-
"""
作业二：Bilibili全站排行榜数据分析（完整修复版）
使用B站真实API爬取数据，支持动态分区映射与自动学习
"""
import sys
import io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from snownlp import SnowNLP
import requests
import time
import os
import json
import re
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 基础配置与工具函数
# ============================================================
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(THIS_DIR, 'charts')
DATA_DIR = os.path.join(THIS_DIR, 'data')
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def _find_zh_font():
    candidates = [
        'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/msyh.ttc',
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/STHeiti Light.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return fm.FontProperties(fname=p)
            except Exception:
                continue
    return None

zh_font = _find_zh_font()

# ============================================================
# 2. 网络请求配置
# ============================================================
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Referer': 'https://www.bilibili.com/'
}
sess = requests.Session()
sess.headers.update(headers)

# ============================================================
# 3. 分区映射管理（核心修复）
# ============================================================
# 最小的备用字典，仅作为最后防线
FALLBACK_TID_NAMES = {
    1: '动画', 4: '音乐', 6: '游戏', 7: '知识', 9: '生活', 10: '鬼畜', 
    13: '娱乐', 14: '影视', 17: '电视剧', 20: '运动', 21: '美食', 
    23: '汽车', 24: '科技'
}

def fetch_all_partitions(session):
    """
    从B站API动态获取全部分区映射
    返回: {tid: tname} 字典
    """
    partitions = {}
    
    try:
        # 方法1: 使用分区列表API（可能返回404）
        resp = session.get('https://api.bilibili.com/x/web-interface/partition/index', timeout=10)
        
        if resp.status_code == 404:
            print("[信息] 主分区API返回404，尝试备用API...")
            # 方法2: 从排行榜API中提取分区信息
            resp = session.get('https://api.bilibili.com/x/web-interface/ranking/v2', timeout=10)
        
        if resp.status_code == 200:
            data = resp.json()
            if data.get('code') == 0:
                # 解析不同可能的数据结构
                if 'data' in data and isinstance(data['data'], dict):
                    # 结构1: data.data.data 包含列表
                    if 'data' in data['data'] and isinstance(data['data']['data'], list):
                        for main_part in data['data']['data']:
                            tid = main_part.get('tid')
                            name = main_part.get('name')
                            if tid and name:
                                partitions[tid] = name
                            # 子分区
                            for sub_part in main_part.get('children', []):
                                sub_tid = sub_part.get('id') or sub_part.get('tid')
                                sub_name = sub_part.get('name')
                                if sub_tid and sub_name:
                                    partitions[sub_tid] = sub_name
                    # 结构2: data.data.list 包含列表
                    elif 'list' in data['data'] and isinstance(data['data']['list'], list):
                        for item in data['data']['list']:
                            tid = item.get('tid')
                            tname = item.get('tname')
                            if tid and tname:
                                partitions[tid] = tname
        
        if partitions:
            print(f"[OK] 动态获取到 {len(partitions)} 个分区映射")
        else:
            print("[警告] 动态获取分区失败，将使用备用字典并开启自动学习")
            
    except Exception as e:
        print(f"[警告] 动态获取分区异常: {e}")
        print("[信息] 将使用备用字典并开启自动学习")
    
    # 合并备用字典
    partitions.update(FALLBACK_TID_NAMES)
    return partitions

# ============================================================
# 4. 主程序
# ============================================================
print("=" * 60)
print("  Bilibili全站排行榜数据分析（完整修复版）")
print("=" * 60)

# 步骤0: 获取分区映射
print("\n  [0/5] 获取分区映射...")
PARTITION_MAP = fetch_all_partitions(sess)
print(f"  当前分区字典大小: {len(PARTITION_MAP)}")

# 步骤1: 爬取排行榜数据
print("\n  [1/5] 获取排行数据...")
try:
    resp = sess.get('https://api.bilibili.com/x/web-interface/ranking', 
                    params={'rid': 0, 'type': 'all'}, timeout=15)
    data = resp.json()
    if data.get('code') != 0:
        print(f"API Error: {data.get('message')}")
        sys.exit(1)
    videos_list = data['data']['list']
except Exception as e:
    print(f"获取排行榜失败: {e}")
    sys.exit(1)

all_videos = []
all_comments = []
unknown_partitions = set()
learned_partitions = set()

for idx, v in enumerate(videos_list):
    aid = v.get('aid')
    if not aid:
        continue
    
    # 获取视频详细信息
    try:
        vresp = sess.get(f'https://api.bilibili.com/x/web-interface/view?aid={aid}', timeout=10)
        vdata = vresp.json()
    except Exception:
        continue
    
    if vdata.get('code') != 0 or not vdata.get('data'):
        continue
    
    vd = vdata['data']
    stat = vd.get('stat', {})
    
    # ====== 核心修复：分区名称获取与自动学习 ======
    tid = vd.get('tid')
    tname = vd.get('tname')  # API可能直接返回名称
    
    # 如果API没有返回tname，从我们的映射字典中获取
    if not tname and tid:
        tname = PARTITION_MAP.get(tid)
    
    # 如果还没有，尝试从API返回的原始数据中提取（某些接口结构不同）
    if not tname:
        # 某些API可能在other字段中包含分区信息
        tname = vd.get('tname') or vd.get('typename') or vd.get('partition', {}).get('name')
    
    # 自动学习：如果API返回了新的分区名，但字典里没有，自动添加
    if tname and tid and '未知' not in tname:
        if tid not in PARTITION_MAP:
            PARTITION_MAP[tid] = tname
            learned_partitions.add(tid)
    
    # 如果最终还是没有，标记为未知并记录
    if not tname:
        tname = f'未知({tid})' if tid else '未知(无ID)'
        if tid:
            unknown_partitions.add(tid)
    # ===========================================
    
    # 提取统计数据
    play = stat.get('view', 0)
    like = stat.get('like', 0)
    danmaku = stat.get('danmaku', 0)
    reply = stat.get('reply', 0)
    favorite = stat.get('favorite', 0)
    coin = stat.get('coin', 0)
    share = stat.get('share', 0)
    
    interaction = like + danmaku + reply + favorite + coin + share
    rate = round(interaction / max(play, 1) * 100, 2)
    
    video_info = {
        '标题': v.get('title', ''),
        'UP主': v.get('author', ''),
        '分区ID': tid,
        '所属分区': tname,
        '播放量': play,
        '点赞数': like,
        '弹幕数': danmaku,
        '评论数': reply,
        '收藏数': favorite,
        '硬币数': coin,
        '分享数': share,
        '互动总量': interaction,
        '互动率(%)': rate
    }
    all_videos.append(video_info)
    
    # 获取评论（前10条）
    try:
        cresp = sess.get(
            'https://api.bilibili.com/x/v2/reply',
            params={'oid': aid, 'type': 1, 'pn': 1, 'ps': 10, 'sort': 2},
            timeout=10
        )
        cdata = cresp.json()
        if cdata.get('code') == 0 and cdata.get('data', {}).get('replies'):
            for r in cdata['data']['replies']:
                all_comments.append({
                    '视频标题': v.get('title', ''),
                    '所属分区': tname,
                    '评论内容': r.get('content', {}).get('message', ''),
                    'UP主': v.get('author', ''),
                    '点赞数': r.get('like', 0),
                    '回复数': r.get('rcount', 0)
                })
    except Exception:
        pass
    
    # 进度提示
    if (idx + 1) % 20 == 0:
        print(f"  已处理 {idx + 1}/{len(videos_list)} 个视频...")
    
    time.sleep(0.5)  # 礼貌延迟

df = pd.DataFrame(all_videos)
comments_df = pd.DataFrame(all_comments)

print(f"\n  获取到 {len(df)} 个视频, {len(comments_df)} 条评论")
if learned_partitions:
    print(f"  [学习] 自动学习了 {len(learned_partitions)} 个新分区: {learned_partitions}")
if unknown_partitions:
    print(f"  [警告] 仍有未知分区ID: {unknown_partitions}")

# ============================================================
# 5. 数据分析与可视化
# ============================================================
print("\n  [2/5] 分区分析与可视化")

# 图1：各分区视频数量占比
plt.figure(figsize=(10, 8))
partition_counts = df['所属分区'].value_counts()
# 合并小分区
total = partition_counts.sum()
threshold = 0.02
small_parts = partition_counts[partition_counts / total < threshold]
main_parts = partition_counts[partition_counts / total >= threshold]
if len(small_parts) > 0:
    other_count = small_parts.sum()
    main_parts['其他'] = other_count
    print(f"[提示] 合并了 {len(small_parts)} 个小分区，共占比 {other_count/total*100:.1f}%")

colors = plt.cm.tab20(np.linspace(0, 1, len(main_parts)))
plt.pie(main_parts.values, labels=main_parts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontproperties': zh_font})
plt.title('B站排行榜前100名各分区占比', fontsize=14, fontproperties=zh_font)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'hw2_partition_pie.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 分区占比饼图")

# 图2：各分区平均互动率
plt.figure(figsize=(12, 6))
partition_rate = df.groupby('所属分区')['互动率(%)'].agg(['mean', 'std']).sort_values('mean', ascending=True)
plt.barh(range(len(partition_rate)), partition_rate['mean'], xerr=partition_rate['std'], 
         color='lightcoral', capsize=3)
plt.yticks(range(len(partition_rate)), partition_rate.index, fontproperties=zh_font, fontsize=9)
plt.xlabel('平均互动率(%)', fontsize=12, fontproperties=zh_font)
plt.title('各分区视频平均互动率对比', fontsize=14, fontproperties=zh_font)
for i, v in enumerate(partition_rate['mean']):
    plt.text(v + 0.1, i, f'{v:.2f}%', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'hw2_partition_interaction.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 分区互动率对比图")

# 图3：播放量与点赞数关系
plt.figure(figsize=(10, 6))
scatter = plt.scatter(df['播放量'], df['点赞数'], c=df['互动率(%)'], 
                      cmap='viridis', s=100, alpha=0.7, edgecolors='black')
plt.colorbar(scatter, label='互动率(%)')
plt.xlabel('播放量', fontsize=12, fontproperties=zh_font)
plt.ylabel('点赞数', fontsize=12, fontproperties=zh_font)
plt.title('播放量与点赞数关系散点图', fontsize=14, fontproperties=zh_font)
plt.xscale('log')
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'hw2_plays_vs_likes.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 播放量与点赞数散点图")

# 图4：播放量TOP10
top10 = df.nlargest(10, '播放量')
plt.figure(figsize=(12, 6))
bars = plt.bar(range(10), top10['播放量'], color='steelblue', width=0.6)
plt.xticks(range(10), [t[:20] + '...' if len(t) > 20 else t for t in top10['标题']], 
           fontproperties=zh_font, rotation=30, fontsize=9)
plt.ylabel('播放量', fontsize=12, fontproperties=zh_font)
plt.title('播放量TOP10视频', fontsize=14, fontproperties=zh_font)
# 添加数值标签
for i, v in enumerate(top10['播放量']):
    plt.text(i, v + max(top10['播放量']) * 0.01, f'{v:,}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'hw2_top10.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] TOP10排行图")

# ============================================================
# 6. 评论情感分析
# ============================================================
print("\n  [3/5] 评论情感分析")

if len(comments_df) > 0:
    sentiments = []
    for text in comments_df['评论内容']:
        try:
            s = SnowNLP(text)
            sentiments.append(s.sentiments)
        except Exception:
            sentiments.append(0.5)
    
    comments_df['情感得分'] = sentiments
    comments_df['情感倾向'] = comments_df['情感得分'].apply(
        lambda x: '正面' if x >= 0.6 else ('负面' if x <= 0.4 else '中性'))
    
    print("  评论情感分布:")
    sentiment_dist = comments_df['情感倾向'].value_counts(normalize=True)
    for k, v in sentiment_dist.items():
        print(f"    {k}: {v*100:.1f}%")
    
    # 情感分布图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sentiment_counts = comments_df['情感倾向'].value_counts()
    colors_sent = {'正面': '#4CAF50', '中性': '#FFC107', '负面': '#F44336'}
    axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                colors=[colors_sent.get(k, '#999') for k in sentiment_counts.index],
                startangle=90, textprops={'fontproperties': zh_font})
    axes[0].set_title('评论情感倾向分布', fontproperties=zh_font, fontsize=13)
    
    # 各分区平均情感得分
    partition_sent = comments_df.groupby('所属分区')['情感得分'].mean().sort_values()
    if len(partition_sent) > 0:
        axes[1].barh(range(len(partition_sent)), partition_sent.values, color='skyblue')
        axes[1].set_yticks(range(len(partition_sent)))
        axes[1].set_yticklabels(partition_sent.index, fontproperties=zh_font, fontsize=9)
        axes[1].set_xlabel('平均情感得分', fontproperties=zh_font)
        axes[1].set_title('各分区评论情感得分对比', fontproperties=zh_font, fontsize=13)
        axes[1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
        for i, v in enumerate(partition_sent.values):
            axes[1].text(v + 0.01, i, f'{v:.2f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'hw2_sentiment.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[OK] 情感分析图")

# ============================================================
# 7. 互动指标相关性分析
# ============================================================
print("\n  [4/5] 互动指标相关性分析")
correlation = df[['播放量', '点赞数', '弹幕数', '评论数', '收藏数', '互动率(%)']].corr()
print("  相关性矩阵:")
print(correlation)

plt.figure(figsize=(10, 8))
plt.imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1)
plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=30, 
           fontproperties=zh_font, fontsize=9)
plt.yticks(range(len(correlation.columns)), correlation.columns, fontproperties=zh_font, fontsize=9)
plt.colorbar(label='相关系数')
plt.title('互动指标相关性热力图', fontsize=14, fontproperties=zh_font)
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(j, i, f'{correlation.iloc[i, j]:.2f}', 
                 ha='center', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'hw2_correlation.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 相关性热力图")

# ============================================================
# 8. 保存数据
# ============================================================
print("\n  [5/5] 保存数据")
df.to_csv(os.path.join(DATA_DIR, 'bilibili_videos.csv'), index=False, encoding='utf-8-sig')
if len(comments_df) > 0:
    comments_df.to_csv(os.path.join(DATA_DIR, 'bilibili_comments.csv'), index=False, encoding='utf-8-sig')

print(f"\n[完成] 数据已保存至 {DATA_DIR}")
print(f"[完成] 图表已保存至 {CHART_DIR}")
print("=" * 60)
print("  作业二所有分析已完成！")
print("=" * 60)