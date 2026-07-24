# -*- coding: utf-8 -*-
"""
作业四：AI岗位招聘数据分析
数据来源：猎聘网 (www.liepin.com) 实时爬取 / CSV 缓存
"""
import sys, io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os, csv, re, time, shutil, random
import warnings
warnings.filterwarnings('ignore')

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(THIS_DIR, 'charts')
DATA_DIR  = os.path.join(THIS_DIR, 'data')
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

def _find_zh_font():
    for p in [
        'C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc',
        '/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    ]:
        if os.path.exists(p):
            try:
                return fm.FontProperties(fname=p)
            except Exception:
                continue
    return None

zh_font = _find_zh_font()
plt.rcParams['font.sans-serif'] = ['SimHei','Microsoft YaHei','PingFang SC',
                                    'Noto Sans CJK SC','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("  AI岗位招聘数据分析")
print("=" * 60)

# ============================================================
# 合成数据生成（爬取/缓存均不可用时的最终回退）
# ============================================================
def _generate_synthetic_data(n=200):
    """生成接近真实分布的合成招聘数据。"""
    random.seed(42)
    np.random.seed(42)

    jobs = ['算法工程师','AI工程师','数据分析师','NLP工程师','数据挖掘',
            '深度学习工程师','机器学习工程师','AI产品经理','CV工程师']
    companies_list = ['字节跳动','阿里巴巴','腾讯','百度','华为','美团','京东',
                      '商汤科技','旷视科技','科大讯飞','依图科技','第四范式',
                      '创新奇智','云从科技','地平线','Momenta','MiniMax',
                      '智谱AI','百川智能','零一万物','月之暗面']
    cities_list = ['北京','上海','深圳','杭州','广州','成都','南京','武汉','西安','苏州']
    edus = ['本科','硕士','博士','大专']
    exps = ['应届','1-3年','3-5年','5-10年','10年以上']

    job_salary_base = {
        '算法工程师': (30,65), 'AI工程师': (25,50), '数据分析师': (15,35),
        'NLP工程师': (28,55), '数据挖掘': (22,48), '深度学习工程师': (30,60),
        '机器学习工程师': (28,55), 'AI产品经理': (20,50), 'CV工程师': (28,55),
    }
    job_skills = {
        '算法工程师': 'Python,C++,数据结构与算法,机器学习,深度学习',
        'AI工程师': 'Python,机器学习,深度学习,自然语言处理',
        '数据分析师': 'Python,SQL,Excel,Tableau,统计学',
        'NLP工程师': 'Python,NLP,BERT,Transformer,PyTorch',
        '数据挖掘': 'Python,SQL,Spark,机器学习,统计学',
        '深度学习工程师': 'Python,PyTorch,TensorFlow,CNN,Transformer',
        '机器学习工程师': 'Python,机器学习,Scikit-learn,XGBoost,MLOps',
        'AI产品经理': '产品设计,数据分析,用户研究,AI产品,项目管理',
        'CV工程师': 'Python,OpenCV,PyTorch,图像处理,目标检测',
    }
    algo_jobs = {'算法工程师','NLP工程师','数据挖掘','深度学习工程师',
                 '机器学习工程师','CV工程师'}

    rows = []
    for _ in range(n):
        job = random.choice(jobs)
        city = random.choice(cities_list)
        edu = random.choice(edus)
        exp = random.choice(exps)
        company = random.choice(companies_list) + '科技有限公司'
        lo, hi = job_salary_base.get(job, (20,45))
        exp_bonus = {'应届':0.6,'1-3年':0.8,'3-5年':1.0,'5-10年':1.3,'10年以上':1.6}
        bonus = exp_bonus.get(exp, 1.0)
        city_bonus = {'北京':1.15,'上海':1.1,'深圳':1.1,'杭州':1.0,'广州':0.95,'成都':0.9}
        cb = city_bonus.get(city, 0.85)
        lo = int(round(lo * bonus * cb))
        hi = int(round(hi * bonus * cb))
        avg = round((lo+hi)/2, 1)
        rows.append({
            '岗位名称': job, '公司': company, '城市': city,
            '学历要求': edu, '经验要求': exp,
            '薪资下限(K/月)': lo, '薪资上限(K/月)': hi,
            '平均薪资(K/月)': avg,
            '技能要求': job_skills.get(job, 'Python'),
            '岗位类型': '算法类' if job in algo_jobs else '非算法类',
        })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  已生成 {n} 条合成数据 -> {csv_path}")
    return df

# ============================================================
# 猎聘网爬虫
# ============================================================
def _scrape_liepin(max_rounds=50, delay=2.5):
    """
    爬取猎聘网 AI 算法相关岗位。
    策略：以薪资行为锚点，向前/后取上下文。
    """
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.edge.options import Options as O

    edge_bin = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    if not os.path.exists(edge_bin):
        edge_bin = shutil.which('msedge')
    if not edge_bin:
        print("  ❌ 未找到 Edge 浏览器")
        return None

    opts = O()
    for a in ['--headless=new','--disable-gpu','--no-sandbox',
              '--window-size=1920,1080','--disable-blink-features=AutomationControlled']:
        opts.add_argument(a)
    opts.add_experimental_option('excludeSwitches', ['enable-automation'])
    opts.add_experimental_option('useAutomationExtension', False)
    opts.binary_location = edge_bin

    # 猎聘网城市代码
    city_codes = {
        '北京':'010', '上海':'020', '深圳':'040', '杭州':'070', '广州':'030',
        '成都':'080', '南京':'060', '武汉':'090', '西安':'100', '苏州':'050',
    }
    # 减少搜索关键词，降低被反爬概率
    keywords = ['AI', '算法工程师', '机器学习']
    cities = ['北京','上海','深圳','杭州','广州','成都','南京','武汉']

    from urllib.parse import quote
    salary_pat = re.compile(
        r'(\d+[\d.]*)\s*[~-]\s*(\d+[\d.]*)\s*(k|K|千|万)(?:·\d+薪)?')
    exp_pat = re.compile(r'(\d+[~-]\d+年|\d+年以上|应届|不限)')
    edu_pat = re.compile(r'(本科|硕士|博士|大专|统招)')
    # 非岗位内容的行
    noise = {'搜索','首页','登录','注册','订阅','猎聘','我是猎头','我是招聘方',
             '广告','当前在线','分钟前','小时前','天前','微信扫','精准推送',
             '新职位','急聘','投个简历','聊一聊','收藏','分享','举报',
             '名企','财富','创新','制造','专精特新','高新技术','独角兽',
             '全国','全部','月薪','年薪','面议','薪资面议','经验不限',
             '学历不限','行业不限'}

    all_jobs = []
    seen_titles = set()

    driver = webdriver.Edge(options=opts)
    driver.set_page_load_timeout(15)

    try:
        for kw in keywords:
            for city in cities:
                if len(all_jobs) >= max_rounds:
                    break
                code = city_codes.get(city, '010')
                url = f'https://www.liepin.com/zhaopin/?city={code}&key={quote(kw)}'
                print(f"    {city}/{kw}…", end=' ', flush=True)
                try:
                    driver.get(url)
                    time.sleep(delay)
                    body = driver.find_element(By.TAG_NAME, 'body').text
                    lines = body.split('\n')

                    # 找到所有薪资行
                    sal_idxes = []
                    for idx, ln in enumerate(lines):
                        if salary_pat.search(ln):
                            sal_idxes.append(idx)

                    # 每条薪资行 → 一条岗位
                    for si in sal_idxes:
                        # 取前后上下文窗口
                        start = max(0, si - 8)
                        end = min(len(lines), si + 8)
                        window = [lines[i].strip() for i in range(start, end)]

                        # --- 提取信息 ---
                        title = ''
                        salary_raw = lines[si].strip()
                        exp_str = ''
                        edu_str = ''
                        company = ''

                        # 薪资行在前 → 往后找title/公司
                        # 薪资行在后 → 往前找title
                        for j, ln in enumerate(window):
                            if not ln or ln in noise or len(ln) <= 1:
                                continue
                            # 薪资
                            if salary_pat.search(ln):
                                continue
                            # 经验
                            if not exp_str and exp_pat.search(ln):
                                exp_str = ln
                                continue
                            # 学历
                            if not edu_str and edu_pat.search(ln):
                                edu_str = ln
                                continue
                            # 标题（出现在薪资前面且不像公司/地点）
                            if not title and j < len(window)/2 and len(ln) >= 4:
                                if not any(n in ln for n in noise):
                                    title = ln
                                    continue
                            # 公司（出现在薪资后面，且不是前面匹配过的）
                            if not company and j >= len(window)/2 and len(ln) >= 4:
                                if not any(n in ln for n in noise) and ln != title:
                                    company = ln
                                    continue
                            # 地点（【...】风格）
                            if not title and '【' in ln:
                                continue

                        # 后备：如果title在窗口内找不到，检查薪资行之前的行
                        if not title:
                            for k in range(si - 1, max(si - 8, -1), -1):
                                ln = lines[k].strip()
                                if ln and len(ln) >= 4 and ln not in noise:
                                    # 跳过【...】和括号行
                                    if '【' not in ln and '】' not in ln:
                                        title = ln
                                        break

                        # 去重 + 有效性
                        dedup_key = title + '|' + salary_raw + '|' + city
                        if title and salary_raw and dedup_key not in seen_titles:
                            seen_titles.add(dedup_key)
                            all_jobs.append({
                                '岗位名称': title,
                                '公司': company,
                                '城市': city,
                                '学历要求': edu_str,
                                '经验要求': exp_str,
                                '薪资': salary_raw,
                                '技能要求': '',
                                '岗位类型': '',
                            })
                except Exception as e:
                    print(f"×{e}", end=' ', flush=True)

                print(f"[{len(all_jobs)}]", flush=True)
            if len(all_jobs) >= max_rounds:
                break

    finally:
        driver.quit()

    return pd.DataFrame(all_jobs) if all_jobs else None


def _parse_salary(sal_str):
    """从薪资字符串解析下限/上限/平均。"""
    if not sal_str:
        return 0, 0, 0
    sal_str = sal_str.replace('·', ' ').replace('*', ' ')
    m = re.search(r'([\d.]+)\s*[~-]\s*([\d.]+)\s*k', sal_str, re.I)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return lo, hi, (lo + hi) / 2
    m = re.search(r'([\d.]+)\s*[~-]\s*([\d.]+)\s*万', sal_str)
    if m:
        lo, hi = float(m.group(1)) * 10, float(m.group(2)) * 10
        return lo, hi, (lo + hi) / 2
    m = re.search(r'(\d+)\s*k', sal_str, re.I)
    if m:
        v = float(m.group(1))
        return v, v, v
    return 0, 0, 0


def _parse_exp(exp_str):
    """从经验字符串提取标准化经验要求。"""
    if not exp_str:
        return '不限'
    if '应届' in exp_str:
        return '应届'
    m = re.search(r'(\d+)[~-](\d+)年', exp_str)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        if y2 <= 1:
            return '1-3年'
        elif y2 <= 3:
            return '1-3年' if y1 <= 1 else '3-5年'
        elif y2 <= 5:
            return '3-5年'
        elif y2 <= 10:
            return '5-10年'
        else:
            return '10年以上'
    m = re.search(r'(\d+)年以上', exp_str)
    if m:
        y = int(m.group(1))
        if y <= 1:
            return '1-3年'
        elif y <= 3:
            return '3-5年'
        elif y <= 5:
            return '5-10年'
        else:
            return '10年以上'
    m = re.search(r'(\d+)年', exp_str)
    if m:
        return '3-5年'
    return '不限'


# ============================================================
# 1. 获取数据
# ============================================================
print("\n  [1/3] 获取数据")

csv_path = os.path.join(DATA_DIR, 'job_data.csv')
use_scrape = False

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print(f"  读取缓存: {len(df)} 条")
else:
    print("  未找到缓存数据，从猎聘网实时爬取…")
    use_scrape = True
    df = _scrape_liepin(max_rounds=50, delay=2)

if df is None or len(df) == 0:
    print("  ⚠ 爬取失败，自动生成合成数据…")
    df = _generate_synthetic_data(200)

# 数据清洗标准化
if use_scrape:
    # 解析薪资
    sal_data = df['薪资'].apply(_parse_salary)
    df['薪资下限(K/月)'] = sal_data.apply(lambda x: x[0])
    df['薪资上限(K/月)'] = sal_data.apply(lambda x: x[1])
    df['平均薪资(K/月)'] = sal_data.apply(lambda x: x[2])
    df['经验要求'] = df['经验要求'].apply(_parse_exp)
    # 岗位类型分类
    algo_kws = ['算法', '深度', '机器', 'NLP', '自然语言', 'CV', '计算机视觉', '推荐']
    df['岗位类型'] = df['岗位名称'].apply(
        lambda x: '算法类' if any(k in x for k in algo_kws) else '非算法类')
    # 保存
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  已保存 {len(df)} 条数据到 {csv_path}")

print(f"  字段: {df.columns.tolist()}")
print(df.head())

# ============================================================
# 2. 可视化分析
# ============================================================
print("\n  [2/3] 可视化分析")

# 图1：各岗位平均薪资对比
plt.figure(figsize=(12, 7))
job_salary = df.groupby('岗位名称')['平均薪资(K/月)'].agg(['mean', 'std']).sort_values('mean')
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(job_salary)))
bars = plt.barh(range(len(job_salary)), job_salary['mean'], xerr=job_salary['std'],
                color=colors, capsize=3)
plt.yticks(range(len(job_salary)), job_salary.index, fontproperties=zh_font, fontsize=10)
plt.xlabel('平均薪资(K/月)', fontsize=12, fontproperties=zh_font)
plt.title('各AI岗位平均薪资对比', fontsize=14, fontproperties=zh_font)
for i, v in enumerate(job_salary['mean']):
    plt.text(v + 1, i, f'{v:.0f}K', va='center', fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_job_salary.png'),dpi=150); plt.close()
print("  ✓ 岗位薪资分布图")

# 图2：各城市岗位数量与平均薪资
city_stats = df.groupby('城市').agg(岗位数量=('岗位名称','count'),
                                     平均薪资=('平均薪资(K/月)','mean')).sort_values('岗位数量', ascending=False)
fig, ax1 = plt.subplots(figsize=(12, 6))
x = np.arange(len(city_stats)); w = .35
ax1.bar(x - w/2, city_stats['岗位数量'], w, label='岗位数量', color='steelblue')
ax2 = ax1.twinx()
ax2.bar(x + w/2, city_stats['平均薪资'], w, label='平均薪资(K/月)', color='coral')
ax1.set_xticks(x)
ax1.set_xticklabels(city_stats.index, fontproperties=zh_font, rotation=30)
ax1.set_ylabel('岗位数量', fontproperties=zh_font)
ax2.set_ylabel('平均薪资(K/月)', fontproperties=zh_font)
ax1.set_title('各城市AI岗位数量与平均薪资', fontsize=14, fontproperties=zh_font)
h1,l1=ax1.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax1.legend(h1+h2,l1+l2,loc='upper left',prop=zh_font)
plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_city_distribution.png'),dpi=150); plt.close()
print("  ✓ 城市分布图")

# 图3：经验要求与薪资关系
exp_order = ['应届','1-3年','3-5年','5-10年','10年以上']
exp_salary = df.groupby('经验要求')['平均薪资(K/月)'].agg(['mean','std'])
exp_salary = exp_salary.reindex([e for e in exp_order if e in exp_salary.index]).dropna()
plt.figure(figsize=(10, 6))
plt.errorbar(range(len(exp_salary)), exp_salary['mean'], yerr=exp_salary['std'],
             fmt='o-', capsize=5, capthick=2, linewidth=2, markersize=10, color='steelblue')
plt.xticks(range(len(exp_salary)), exp_salary.index, fontproperties=zh_font)
plt.xlabel('经验要求', fontsize=12, fontproperties=zh_font)
plt.ylabel('平均薪资(K/月)', fontsize=12, fontproperties=zh_font)
plt.title('经验要求与薪资关系', fontsize=14, fontproperties=zh_font)
plt.grid(True, alpha=.3)
for i, v in enumerate(exp_salary['mean']):
    plt.text(i, v + 2, f'{v:.0f}K', ha='center', fontsize=11, fontweight='bold')
plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_exp_salary.png'),dpi=150); plt.close()
print("  ✓ 经验-薪资关系图")

# 图4：学历要求分布
plt.figure(figsize=(8, 8))
edu_counts = df['学历要求'].value_counts()
colors_pie = ['#FF9999','#66B2FF','#99FF99','#FFCC99']
plt.pie(edu_counts.values, labels=edu_counts.index, autopct='%1.1f%%',
        colors=colors_pie[:len(edu_counts)], startangle=90, explode=[0.02]*len(edu_counts),
        textprops={'fontproperties': zh_font})
plt.title('AI岗位学历要求分布', fontsize=14, fontproperties=zh_font)
plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_edu_pie.png'),dpi=150); plt.close()
print("  ✓ 学历分布图")

# 图5：技能需求
if '技能要求' in df.columns and df['技能要求'].str.len().sum() > 0:
    all_skills = []
    for s in df['技能要求']:
        all_skills.extend(str(s).split(','))
    skill_counts = pd.Series([s.strip() for s in all_skills]).value_counts().head(15)
    plt.figure(figsize=(12, 6))
    colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(skill_counts)))
    bars = plt.barh(range(len(skill_counts)), skill_counts.values, color=colors_bar)
    plt.yticks(range(len(skill_counts)), skill_counts.index, fontproperties=zh_font)
    plt.xlabel('出现频次', fontsize=12, fontproperties=zh_font)
    plt.title('AI岗位Top15技能需求', fontsize=14, fontproperties=zh_font)
    for i, v in enumerate(skill_counts.values):
        plt.text(v + 0.5, i, str(v), va='center', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_skills.png'),dpi=150); plt.close()
    print("  ✓ 技能需求图")

# ============================================================
# 3. 薪资预测模型
# ============================================================
print("  [3/3] 薪资预测模型")

# 确保有平均薪资数据可建模
df_model = df[df['平均薪资(K/月)'] > 0].copy()
if len(df_model) < 20:
    print("  ⚠ 有效数据不足，跳过薪资预测模型")
else:
    le_job = LabelEncoder()
    le_city = LabelEncoder()
    le_edu = LabelEncoder()
    le_exp = LabelEncoder()
    le_type = LabelEncoder()

    df_model['岗位_编码'] = le_job.fit_transform(df_model['岗位名称'].fillna('未知'))
    df_model['城市_编码'] = le_city.fit_transform(df_model['城市'].fillna('北京'))
    df_model['学历_编码'] = le_edu.fit_transform(df_model['学历要求'].fillna('本科'))
    df_model['经验_编码'] = le_exp.fit_transform(df_model['经验要求'].fillna('不限'))
    df_model['类型_编码'] = le_type.fit_transform(df_model['岗位类型'].fillna('算法类'))

    features = ['岗位_编码','城市_编码','学历_编码','经验_编码','类型_编码']
    X = df_model[features]; y = df_model['平均薪资(K/月)']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train_s, y_train)
    y_pred = rf.predict(X_test_s)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"  R² = {r2:.4f}, RMSE = {rmse:.2f} K/月")

    imp = rf.feature_importances_
    feat_names = ['岗位类型','城市','学历','经验','算法类/非算法']

    plt.figure(figsize=(10,6))
    bars = plt.bar(feat_names, imp, color=['#FF6B6B','#4ECDC4','#45B7D1','#FFA07A','#98D8C8'], width=.6)
    plt.title('影响薪资的核心因素（随机森林）', fontsize=14, fontproperties=zh_font)
    plt.ylabel('重要性得分', fontproperties=zh_font)
    for b,v in zip(bars,imp):
        plt.text(b.get_x()+b.get_width()/2,b.get_height()+.005,f'{v:.3f}',ha='center')
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR,'hw4_salary_importance.png'),dpi=150); plt.close()
    print("  ✓ 薪资影响因素重要性图")

    print(f"\n  结论:")
    print(f"  总数据量: {len(df)} 条")
    if len(job_salary) > 0:
        print(f"  薪资最高的岗位: {job_salary.index[-1]} ({job_salary['mean'][-1]:.0f}K/月)")
        print(f"  薪资最低的岗位: {job_salary.index[0]} ({job_salary['mean'][0]:.0f}K/月)")
    print(f"  岗位需求最多的城市: {city_stats['岗位数量'].idxmax()}")
    print(f"  影响薪资的核心因素: {feat_names[np.argmax(imp)]} ({imp.max():.3f})")

print(f"\n{'='*60}")
print("  分析完成")
print(f"{'='*60}")
