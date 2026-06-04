# CQF 自学教程 - Module 5: 数据科学与机器学习

> **Certificate in Quantitative Finance (CQF) 自学系列**
>
> 本模块系统讲解数据科学与机器学习在量化金融中的应用，涵盖从数据预处理到深度学习的完整知识体系，并结合量化交易策略开发进行实战教学。

---

## 目录

- [5.1 机器学习在金融中的角色](#51-机器学习在金融中的角色)
- [5.2 数据预处理与特征工程](#52-数据预处理与特征工程)
- [5.3 线性模型](#53-线性模型)
- [5.4 分类模型](#54-分类模型)
- [5.5 集成方法](#55-集成方法)
- [5.6 无监督学习](#56-无监督学习)
- [5.7 深度学习](#57-深度学习)
- [5.8 模型评估与验证](#58-模型评估与验证)
- [5.9 完整实战项目：机器学习多因子选股策略](#59-完整实战项目机器学习多因子选股策略)

---

## 5.1 机器学习在金融中的角色

### 5.1.1 为什么量化需要机器学习

传统量化金融依赖于明确的数学模型和统计方法，如Black-Scholes期权定价模型、CAPM资本资产定价模型、GARCH波动率模型等。这些模型基于严格的假设条件，在特定场景下表现良好，但面对复杂的市场环境时往往力不从心。机器学习为量化金融带来了以下核心价值：

**1. 非线性关系建模能力**

金融市场中的变量关系往往是非线性的。例如，波动率与收益率的关系、风险因子的交互效应等。传统线性模型难以捕捉这些复杂关系，而机器学习模型（如神经网络、随机森林）天然具备非线性拟合能力。

**2. 高维数据处理能力**

现代量化投资面临的维度灾难问题日益严重。以A股市场为例，仅技术指标就有数百种，加上基本面因子、另类数据特征，特征空间可能高达数千维。机器学习中的正则化技术和降维方法（如PCA、LASSO）能够有效处理高维问题。

**3. 自适应学习能力**

金融市场是动态演化的，规律不断变化。机器学习模型可以通过在线学习（Online Learning）或定期重训练来适应市场环境的变化，这是传统静态模型无法比拟的。

**4. 模式识别能力**

机器学习擅长从海量数据中识别隐含模式，如：
- 价格序列中的微观结构模式
- 财报文本中的情绪信号
- 供应链数据中的领先指标
- 卫星图像中的经济活动信号

**5. 典型应用场景**

| 应用领域 | 具体任务 | 常用方法 |
|---------|---------|---------|
| 因子挖掘 | 发现新的Alpha因子 | 无监督学习、特征选择 |
| 资产定价 | 预测资产未来收益 | 回归模型、集成方法 |
| 风险管理 | 预测违约概率、极端风险 | 分类模型、深度学习 |
| 交易执行 | 优化订单执行路径 | 强化学习 |
| 投资组合 | 动态资产配置 | 强化学习、均值-方差优化 |
| 情绪分析 | 从新闻/社交媒体提取信号 | NLP、深度学习 |
| 高频交易 | 毫秒级信号识别 | 深度学习、在线学习 |

### 5.1.2 机器学习的分类

机器学习按照学习范式可以分为三大类：

**1. 监督学习（Supervised Learning）**

监督学习是最常用的机器学习范式，模型从带有标签的训练数据中学习输入到输出的映射关系。

- **回归问题**：预测连续值。例如，预测某只股票未来5日的收益率。
- **分类问题**：预测离散类别。例如，预测某只股票明天是涨还是跌。

数学表达：给定训练集 $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$，学习映射函数 $f: \mathcal{X} \rightarrow \mathcal{Y}$，使得 $f(\mathbf{x}) \approx y$。

**2. 无监督学习（Unsupervised Learning）**

无监督学习处理没有标签的数据，目标是发现数据中的内在结构。

- **聚类**：将相似对象分组。例如，将股票按相似的价格行为聚类。
- **降维**：减少特征维度同时保留关键信息。例如，用PCA提取主要风险因子。
- **密度估计**：估计数据的概率分布。例如，估计收益率分布的尾部特征。

数学表达：给定数据集 $\{\mathbf{x}_i\}_{i=1}^{N}$，发现数据中的结构或模式。

**3. 强化学习（Reinforcement Learning）**

强化学习通过与环境交互来学习最优策略，智能体（Agent）在每一步采取动作（Action），环境返回奖励（Reward），目标是最大化累积奖励。

- **动态资产配置**：根据市场状态调整仓位
- **最优执行**：拆分大额订单以最小化市场冲击
- **做市策略**：动态调整买卖报价

数学表达：在状态 $s_t$ 下采取动作 $a_t$，获得奖励 $r_t$，转移到状态 $s_{t+1}$。目标是最大化累积奖励的期望：

$$
\max_{\pi} \mathbb{E}\left[\sum_{t=0}^{T} \gamma^t r_t \mid \pi\right]
$$

其中 $\gamma \in (0, 1)$ 是折扣因子，$\pi$ 是策略函数。

**4. 半监督学习（Semi-supervised Learning）**

半监督学习结合了监督学习和无监督学习，利用少量有标签数据和大量无标签数据进行训练。在金融中，有标签数据（如历史收益率）相对有限，而未标注的市场数据（如价格序列、新闻文本）非常丰富。

**5. 自监督学习（Self-supervised Learning）**

自监督学习是无监督学习的一种特殊形式，模型从数据本身生成标签。例如，在时间序列中，可以用前 $t-1$ 步的数据预测第 $t$ 步，以此作为"伪标签"来预训练模型。

### 5.1.3 金融数据的特殊性

金融数据与典型的机器学习数据（如图像、文本）有本质区别，这些特殊性直接影响了建模策略的选择。

**1. 非平稳性（Non-stationarity）**

金融时间序列的统计特性（均值、方差、分布）随时间变化。这是金融数据最核心的特征。

$$
P(X_{t+1} \mid X_t, X_{t-1}, \ldots) \neq P(X_{t'+1} \mid X_{t'}, X_{t'-1}, \ldots) \quad \text{for } t \neq t'
$$

非平稳性意味着：
- 历史数据中的模式可能在未来失效
- 模型需要定期重训练
- 样本外（Out-of-Sample）表现可能远差于样本内（In-Sample）

**2. 低信噪比（Low Signal-to-Noise Ratio）**

金融数据中的信号（可预测成分）非常微弱，被大量噪声所掩盖。

$$
\text{SNR} = \frac{\text{Signal Power}}{\text{Noise Power}} \approx 0.01 \sim 0.1
$$

相比之下，图像识别的SNR可能高达10以上。低信噪比意味着：
- 需要大量数据才能提取有效信号
- 模型容易过拟合噪声
- 特征工程尤为重要

**3. 厚尾分布（Heavy Tails）**

金融收益率分布的尾部远比正态分布厚，存在显著的偏度和峰度。

$$
\mathbb{E}[|r|^k] \to \infty \quad \text{for } k \geq 3 \text{ (in many cases)}
$$

这意味着极端事件（黑天鹅）的发生概率远高于正态分布的预测。

**4. 自相关性（Autocorrelation）**

金融时间序列存在显著的自相关性：
- **收益率的短期自相关**：高频数据中可能存在微弱的自相关
- **波动率聚集（Volatility Clustering）**：大波动后跟随大波动
- **成交量的自相关**：成交量变化往往持续

**5. 幂律分布（Power Law）**

金融数据中广泛存在幂律分布：
- 价格变动的分布近似幂律
- 交易量的分布近似幂律
- 持有期的分布近似幂律

$$
P(X > x) \propto x^{-\alpha}
$$

### 5.1.4 常见陷阱：过拟合、前视偏差、数据窥探

**1. 过拟合（Overfitting）**

过拟合是机器学习在金融中面临的最大挑战。当模型过于复杂时，它会"记住"训练数据中的噪声，导致样本外表现极差。

$$
\text{训练误差} \ll \text{测试误差}
$$

过拟合的表现：
- 样本内夏普比率很高（如 > 3），但样本外夏普比率为负
- 随着训练时间增加，验证集误差先降后升
- 模型参数过多，训练数据不足

过拟合的数学解释：

考虑模型复杂度与偏差-方差权衡：

$$
\text{泛化误差} = \text{Bias}^2 + \text{Variance} + \text{不可约误差}
$$

- **偏差（Bias）**：模型假设过于简单导致的误差
- **方差（Variance）**：模型对训练数据微小变化的敏感度
- **不可约误差**：数据本身噪声带来的误差

过拟合对应高方差、低偏差的情况。

**防止过拟合的策略：**
- 交叉验证（Cross-Validation）
- 正则化（Regularization）：L1/L2正则化
- 早停（Early Stopping）
- 降低模型复杂度
- 增加训练数据量
- 集成方法（Bagging）

**2. 前视偏差（Look-Ahead Bias）**

前视偏差是指在模型训练中使用了在真实交易时不可获得的信息。这是量化研究中最容易犯的错误之一。

常见的前视偏差场景：

```python
# 错误示例：使用了未来信息计算特征
df['return_5d'] = df['close'].pct_change(5)  # 5日收益率
df['signal'] = df['return_5d'].shift(-1)       # 错误！shift(-1)使用了未来数据

# 正确做法：确保所有特征只使用当前及历史数据
df['return_5d'] = df['close'].pct_change(5)
df['label'] = df['close'].pct_change(5).shift(-5)  # 标签是未来5日收益率
```

**3. 数据窥探（Data Snooping）**

数据窥探是指反复使用同一组数据来开发和验证策略，导致策略的"好表现"实际上是对数据的过度拟合。

数据窥探偏差的数学量化：

假设我们对 $k$ 个策略进行测试，每个策略的真实胜率为 $p$，则至少有一个策略表现"显著"（p值 < 0.05）的概率为：

$$
P(\text{至少一个显著}) = 1 - (1 - 0.05)^k
$$

当 $k = 100$ 时，$P \approx 0.994$，几乎必然能找到一个"显著"的策略。

**多重检验校正方法：**

- **Bonferroni校正**：将显著性水平除以检验次数 $\alpha' = \alpha / k$
- **False Discovery Rate (FDR)**：控制错误发现率的期望值
- **White's Reality Check**：检验最优策略是否真的优于基准
- **Deflated Sharpe Ratio**：考虑策略搜索次数后的调整夏普比率

```python
import numpy as np
from scipy import stats

def deflated_sharpe_ratio(observed_sr, sr_distribution, n_trials, skewness=0, kurtosis=0):
    """
    通胀调整夏普比率（Deflated Sharpe Ratio）
    考虑了多重检验和数据窥探的影响
    
    参数:
        observed_sr: 观察到的夏普比率
        sr_distribution: 基准策略的夏普比率分布
        n_trials: 策略测试次数
        skewness: 策略收益率的偏度
        kurtosis: 策略收益率的超额峰度
    返回:
        deflated_sr: 调整后的夏普比率
    """
    # 计算基准夏普比率的期望和标准差
    sr0 = np.mean(sr_distribution)
    sr_std = np.std(sr_distribution)
    
    # 考虑偏度和峰度对夏普比率分布的影响
    n = len(sr_distribution)
    sr0_adj = sr0 * np.sqrt((1 - skewness * sr0 + (kurtosis - 1) / 4 * sr0**2) / (1 - 1/n))
    
    # 计算调整后的夏普比率
    deflated_sr = (observed_sr - sr0_adj) / sr_std
    
    return deflated_sr

# 示例：假设测试了100个策略
np.random.seed(42)
n_strategies = 100
n_days = 252
sharpe_ratios = np.random.normal(0.5, 0.8, n_strategies)
best_sr = np.max(sharpe_ratios)

print(f"测试了 {n_strategies} 个策略")
print(f"最佳夏普比率: {best_sr:.2f}")
print(f"通胀调整后夏普比率: {deflated_sharpe_ratio(best_sr, sharpe_ratios, n_strategies):.2f}")
```

**4. 幸存者偏差（Survivorship Bias）**

幸存者偏差是指只使用当前仍在交易的资产数据，忽略了已经退市或失败的资产，导致对策略表现的高估。

```python
# 错误：只使用当前沪深300成分股进行回测
# 正确：使用包含已退市股票的全量历史数据
```

### 5.1.5 Python示例：金融数据的基本统计分析

```python
"""
5.1.5 金融数据基本统计分析
展示金融数据的特殊性：非正态性、厚尾、波动率聚集等
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 模拟金融收益率数据
# ============================================================
np.random.seed(42)
n_days = 2520  # 约10年的交易日

# 模拟GARCH(1,1)过程
def simulate_garch(n, mu=0.0001, omega=0.000001, alpha=0.1, beta=0.85):
    """
    模拟GARCH(1,1)过程
    参数:
        n: 模拟天数
        mu: 均值收益率
        omega: GARCH常数项
        alpha: ARCH系数（残差平方的权重）
        beta: GARCH系数（滞后方差的权重）
    """
    returns = np.zeros(n)
    variance = np.zeros(n)
    
    # 初始化
    returns[0] = mu + np.random.normal(0, 0.01)
    variance[0] = omega + alpha * returns[0]**2
    
    for t in range(1, n):
        variance[t] = omega + alpha * returns[t-1]**2 + beta * variance[t-1]
        returns[t] = mu + np.random.normal(0, np.sqrt(variance[t]))
    
    return returns, variance

returns, variance = simulate_garch(n_days)

# 添加厚尾特征（用t分布替代正态分布）
def simulate_t_garch(n, mu=0.0001, omega=0.000001, alpha=0.1, beta=0.85, df=5):
    """模拟具有t分布残差的GARCH过程（厚尾）"""
    returns = np.zeros(n)
    variance = np.zeros(n)
    
    returns[0] = mu + stats.t.rvs(df, scale=0.01)
    variance[0] = omega + alpha * returns[0]**2
    
    for t in range(1, n):
        variance[t] = omega + alpha * returns[t-1]**2 + beta * variance[t-1]
        returns[t] = mu + stats.t.rvs(df, scale=np.sqrt(variance[t]))
    
    return returns, variance

t_returns, t_variance = simulate_t_garch(n_days)

# ============================================================
# 2. 统计特征分析
# ============================================================
print("=" * 60)
print("金融收益率统计特征分析")
print("=" * 60)

for name, ret in [("GARCH-Normal", returns), ("GARCH-t", t_returns)]:
    print(f"\n--- {name} ---")
    print(f"均值:     {np.mean(ret):.6f}")
    print(f"标准差:   {np.std(ret):.6f}")
    print(f"偏度:     {stats.skew(ret):.4f}")
    print(f"峰度:     {stats.kurtosis(ret):.4f}")
    print(f"JB统计量: {stats.jarque_bera(ret)[0]:.2f}")
    print(f"JB p值:   {stats.jarque_bera(ret)[1]:.6f}")
    
    # 正态性检验
    jb_stat, jb_pval = stats.jarque_bera(ret)
    if jb_pval < 0.05:
        print("-> 拒绝正态分布假设（p < 0.05）")
    else:
        print("-> 不能拒绝正态分布假设")

# ============================================================
# 3. 自相关性检验
# ============================================================
print("\n" + "=" * 60)
print("自相关性检验（Ljung-Box）")
print("=" * 60)

for lag in [1, 5, 10, 20]:
    lb_stat, lb_pval = stats.acorr_ljungbox(returns, lags=[lag])
    print(f"收益率滞后{lag:2d}期: LB统计量={lb_stat[0]:.2f}, p值={lb_pval[0]:.4f}")

print()
for lag in [1, 5, 10, 20]:
    lb_stat, lb_pval = stats.acorr_ljungbox(returns**2, lags=[lag])
    print(f"收益率平方滞后{lag:2d}期: LB统计量={lb_stat[0]:.2f}, p值={lb_pval[0]:.4f}")

# ============================================================
# 4. 非平稳性检验（ADF检验）
# ============================================================
from statsmodels.tsa.stattools import adfuller

print("\n" + "=" * 60)
print("非平稳性检验（ADF检验）")
print("=" * 60)

# 模拟价格序列（累积收益率）
prices = 100 * np.exp(np.cumsum(returns))

# 对价格进行ADF检验
adf_stat, adf_pval, _, _, _, _ = adfuller(prices, autolag='AIC')
print(f"价格序列 ADF统计量: {adf_stat:.4f}, p值: {adf_pval:.4f}")
print(f"-> 价格序列{'非平稳' if adf_pval > 0.05 else '平稳'}")

# 对收益率进行ADF检验
adf_stat, adf_pval, _, _, _, _ = adfuller(returns, autolag='AIC')
print(f"收益率序列 ADF统计量: {adf_stat:.4f}, p值: {adf_pval:.4f}")
print(f"-> 收益率序列{'非平稳' if adf_pval > 0.05 else '平稳'}")

# ============================================================
# 5. 可视化
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# (a) 价格序列
axes[0, 0].plot(prices, linewidth=0.5)
axes[0, 0].set_title('(a) 模拟价格序列')
axes[0, 0].set_xlabel('交易日')
axes[0, 0].set_ylabel('价格')

# (b) 收益率序列
axes[0, 1].plot(returns, linewidth=0.3, alpha=0.7)
axes[0, 1].set_title('(b) 日收益率序列')
axes[0, 1].set_xlabel('交易日')
axes[0, 1].set_ylabel('收益率')

# (c) 波动率聚集
axes[0, 2].plot(np.sqrt(variance), linewidth=0.5, color='red')
axes[0, 2].set_title('(c) 条件波动率（GARCH）')
axes[0, 2].set_xlabel('交易日')
axes[0, 2].set_ylabel('波动率')

# (d) 收益率分布 vs 正态分布
axes[1, 0].hist(returns, bins=100, density=True, alpha=0.6, label='实际分布')
x = np.linspace(np.min(returns), np.max(returns), 200)
axes[1, 0].plot(x, stats.norm.pdf(x, np.mean(returns), np.std(returns)),
                'r-', linewidth=2, label='正态分布')
axes[1, 0].set_title('(d) 收益率分布 vs 正态分布')
axes[1, 0].legend()
axes[1, 0].set_xlabel('收益率')
axes[1, 0].set_ylabel('概率密度')

# (e) Q-Q图
stats.probplot(returns, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('(e) Q-Q图（正态分布）')

# (f) 自相关函数
from statsmodels.graphics.tsaplots import plot_acf
plot_acf(returns, lags=40, ax=axes[1, 2])
axes[1, 2].set_title('(f) 收益率自相关函数')

plt.tight_layout()
plt.savefig('financial_data_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n分析完成！图表已保存。")
```

### 5.1.6 练习题

**练习1：** 解释为什么在金融数据上使用标准的K折交叉验证可能导致过拟合估计？请从时序依赖性的角度分析。

**练习2：** 假设你测试了200个交易策略，其中最佳策略的样本内夏普比率为2.5。请计算：
- (a) 至少有一个策略夏普比率超过2.5的概率（假设真实夏普比率服从 $N(0.5, 1.0)$）
- (b) 如何使用Bonferroni校正判断该策略是否显著

**练习3：** 编写Python代码，模拟一个具有以下特征的收益率序列：
- 年化均值收益率为8%
- 年化波动率为20%
- 偏度为-0.5（左偏）
- 峰度为5（厚尾）
并检验其统计特性。

**练习4：** 解释"数据窥探偏差"与"过拟合"的区别，并说明它们之间的关系。

**练习5：** 在量化研究中，为什么说"前视偏差比过拟合更危险"？请举例说明。

### 5.1.7 练习题参考答案

**练习1参考答案：**

标准的K折交叉验证将数据随机分成K份，轮流用K-1份训练、1份验证。但在金融时间序列中，数据点之间存在时序依赖性（自相关、波动率聚集等）。随机划分会破坏时间顺序，导致：

1. **信息泄漏**：训练集中可能包含验证集之后的时序信息，因为自相关性使得"过去"的数据对"未来"有预测力。这在真实交易中是不可获得的。

2. **低估泛化误差**：由于时序依赖性被破坏，验证误差不能真实反映模型在未知时间段的预测能力。

正确的做法是使用时序交叉验证（Time Series Split），确保训练集始终在验证集之前。

**练习2参考答案：**

```python
import numpy as np
from scipy import stats

# (a) 至少有一个策略夏普比率超过2.5的概率
n_trials = 200
mu_sr = 0.5  # 真实夏普比率的均值
std_sr = 1.0  # 真实夏普比率的标准差

# 单个策略夏普比率超过2.5的概率
p_single = 1 - stats.norm.cdf(2.5, loc=mu_sr, scale=std_sr)
print(f"单个策略SR > 2.5的概率: {p_single:.6f}")

# 至少一个策略超过2.5的概率
p_at_least_one = 1 - (1 - p_single) ** n_trials
print(f"至少一个策略SR > 2.5的概率: {p_at_least_one:.6f}")

# (b) Bonferroni校正
alpha = 0.05
alpha_bonferroni = alpha / n_trials
print(f"\nBonferroni校正后的显著性水平: {alpha_bonferroni:.6f}")

# 对应的临界值
z_critical = stats.norm.ppf(1 - alpha_bonferroni)
print(f"校正后的临界SR值: {z_critical:.2f}")

# 判断2.5是否显著
if 2.5 > z_critical:
    print("-> 校正后，SR=2.5 仍然显著")
else:
    print("-> 校正后，SR=2.5 不显著")
```

**练习3参考答案：**

```python
import numpy as np
from scipy import stats

def simulate_skewed_kurtotic(n_days, annual_return=0.08, annual_vol=0.20,
                               skewness=-0.5, kurtosis=5):
    """
    模拟具有指定偏度和峰度的收益率序列
    使用Johnson SU分布近似
    """
    # 转换为日参数
    daily_return = annual_return / 252
    daily_vol = annual_vol / np.sqrt(252)
    
    # 使用正态分布的Cornish-Fisher展开来引入偏度和峰度
    # 或者直接使用scipy的johnsonsu分布
    # Johnson SU分布参数拟合
    a, b, loc, scale = stats.johnsonsu.fit(
        np.random.normal(daily_return, daily_vol, 10000),
        floc=daily_return, fscale=daily_vol
    )
    
    # 调整参数以匹配目标偏度和峰度
    # 这里使用简化的方法：混合正态分布
    # 主分布：80%权重
    # 尾部分布：20%权重，更大波动率
    
    returns = np.zeros(n_days)
    for i in range(n_days):
        if np.random.random() < 0.8:
            returns[i] = np.random.normal(daily_return, daily_vol)
        else:
            returns[i] = np.random.normal(daily_return * 0.5, daily_vol * 2.5)
    
    # 调整偏度
    returns = returns - np.sign(returns - np.mean(returns)) * abs(skewness) * daily_vol * 0.1
    
    # 检验统计特性
    print(f"模拟收益率统计特性:")
    print(f"  年化均值收益率: {np.mean(returns) * 252:.4f}")
    print(f"  年化波动率:     {np.std(returns) * np.sqrt(252):.4f}")
    print(f"  偏度:           {stats.skew(returns):.4f}")
    print(f"  峰度:           {stats.kurtosis(returns):.4f}")
    
    return returns

np.random.seed(42)
returns = simulate_skewed_kurtotic(2520)
```

**练习4参考答案：**

**数据窥探偏差（Data Snooping Bias）**：研究者反复使用同一组数据测试大量策略或模型，最终选择的"最佳"策略实际上只是对数据集的偶然拟合。偏差来源于**多次测试**本身，即使每个单独的测试都是正确进行的。

**过拟合（Overfitting）**：单个模型在训练数据上表现过好，以至于学到了数据中的噪声而非真实模式。偏差来源于**模型复杂度**过高或**训练数据不足**。

**关系**：
- 数据窥探可以看作是一种"宏观的过拟合"——在策略选择层面上的过拟合
- 过拟合是"微观的数据窥探"——在单个模型训练中的过拟合
- 两者都导致样本外表现远差于样本内表现
- 防止数据窥探需要控制多重检验（如Bonferroni校正），防止过拟合需要正则化和交叉验证

**练习5参考答案：**

前视偏差比过拟合更危险的原因：

1. **不可检测性**：过拟合可以通过交叉验证来检测（训练误差远低于验证误差），但前视偏差往往不易察觉，因为模型在回测中表现"很好"。

2. **完全失效**：过拟合的模型在实盘中表现会变差，但可能仍有微弱的预测能力。前视偏差的模型在实盘中完全失效，因为使用了不可能获得的未来信息。

3. **法律风险**：前视偏差可能导致基于错误信息做出交易决策，在某些监管环境下可能涉及合规问题。

**举例**：假设你在构建一个因子模型时，使用了公司财报发布日的财务数据。如果回测中假设当天就能获得财报数据，但实际上财报是在收盘后才发布的，这就是前视偏差。回测中策略看起来很好（因为"提前"知道了信息），但实盘中完全无法复现。

---

## 5.2 数据预处理与特征工程

### 5.2.1 金融数据清洗

数据清洗是量化研究中最基础但最关键的步骤。Garbage in, garbage out -- 脏数据会导致错误的模型和错误的交易决策。

**1. 数据质量检查**

```python
"""
5.2.1 金融数据清洗完整实现
"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

def check_data_quality(df, price_col='close', volume_col='volume'):
    """
    全面检查金融数据质量
    
    参数:
        df: 包含金融数据的DataFrame
        price_col: 价格列名
        volume_col: 成交量列名
    返回:
        report: 数据质量报告字典
    """
    report = {}
    
    # 1. 缺失值检查
    missing = df.isnull().sum()
    missing_pct = missing / len(df) * 100
    report['missing_values'] = pd.DataFrame({
        '缺失数量': missing,
        '缺失比例(%)': missing_pct
    }).sort_values('缺失比例(%)', ascending=False)
    
    # 2. 重复行检查
    report['duplicate_rows'] = df.duplicated().sum()
    
    # 3. 价格合理性检查
    # 价格应为正数
    report['negative_prices'] = (df[price_col] <= 0).sum()
    
    # 4. 价格跳跃检查（单日涨跌幅超过20%为异常）
    returns = df[price_col].pct_change()
    extreme_moves = (returns.abs() > 0.20).sum()
    report['extreme_price_moves'] = extreme_moves
    
    # 5. 成交量合理性检查
    report['zero_volume'] = (df[volume_col] == 0).sum()
    report['negative_volume'] = (df[volume_col] < 0).sum()
    
    # 6. 数据连续性检查（交易日缺失）
    if hasattr(df.index, 'is_business_day'):
        expected_days = pd.bdate_range(df.index.min(), df.index.max())
        missing_days = len(expected_days) - len(df)
        report['missing_trading_days'] = missing_days
    
    # 7. 价格序列单调性检查（复权后应大致单调）
    # 检测可能的复权错误
    price_changes = df[price_col].diff()
    large_drops = (price_changes < -df[price_col].shift(1) * 0.5).sum()
    report['suspicious_large_drops'] = large_drops
    
    return report

# 示例：生成模拟数据并检查质量
np.random.seed(42)
dates = pd.bdate_range('2020-01-01', '2023-12-31')
n = len(dates)

# 模拟股票数据（含一些异常）
prices = 100 * np.cumprod(1 + np.random.normal(0.0005, 0.02, n))
volumes = np.random.randint(100000, 10000000, n).astype(float)

# 人为添加一些数据问题
prices[50] = np.nan          # 缺失值
prices[100] = -5             # 异常负价格
volumes[200] = 0             # 零成交量
prices[300] = prices[299] * 1.5  # 异常跳跃

df = pd.DataFrame({
    'date': dates,
    'close': prices,
    'volume': volumes
}).set_index('date')

# 检查数据质量
report = check_data_quality(df)
print("=" * 60)
print("数据质量检查报告")
print("=" * 60)
for key, value in report.items():
    print(f"\n{key}:")
    print(value if isinstance(value, (int, float)) else value.to_string())
```

**2. 缺失值处理**

金融数据中缺失值的处理需要特别注意，不同的处理方法会影响后续分析结果。

```python
def handle_missing_values(df, method='forward_fill', price_col='close', 
                          threshold=0.05):
    """
    处理金融数据中的缺失值
    
    参数:
        df: 数据DataFrame
        method: 缺失值处理方法
            - 'forward_fill': 前向填充（默认，适合价格数据）
            - 'interpolate': 线性插值
            - 'drop': 删除缺失行
            - 'market_impute': 使用市场均值填充
        price_col: 价格列名
        threshold: 缺失比例阈值，超过则删除该列
    """
    df_clean = df.copy()
    
    # 检查缺失比例
    missing_pct = df_clean.isnull().sum() / len(df_clean)
    
    # 删除缺失比例超过阈值的列
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    if cols_to_drop:
        print(f"删除缺失比例超过{threshold*100}%的列: {cols_to_drop}")
        df_clean = df_clean.drop(columns=cols_to_drop)
    
    # 处理剩余缺失值
    if method == 'forward_fill':
        # 前向填充（金融数据最常用）
        # 价格数据用前值填充是合理的（假设持有不交易）
        df_clean = df_clean.fillna(method='ffill')
        # 如果第一行缺失，用后向填充
        df_clean = df_clean.fillna(method='bfill')
        
    elif method == 'interpolate':
        # 线性插值（适合少量缺失）
        df_clean = df_clean.interpolate(method='linear')
        
    elif method == 'drop':
        df_clean = df_clean.dropna()
        
    elif method == 'market_impute':
        # 用截面均值填充（适合横截面数据）
        for col in df_clean.columns:
            if df_clean[col].isnull().any():
                col_mean = df_clean[col].mean()
                df_clean[col] = df_clean[col].fillna(col_mean)
    
    return df_clean

# 使用示例
df_clean = handle_missing_values(df, method='forward_fill')
print(f"\n清洗前: {df.isnull().sum().sum()} 个缺失值")
print(f"清洗后: {df_clean.isnull().sum().sum()} 个缺失值")
```

**3. 异常值检测与处理**

```python
def detect_outliers(df, col, method='zscore', threshold=3):
    """
    检测金融数据中的异常值
    
    参数:
        df: 数据DataFrame
        col: 要检测的列名
        method: 检测方法
            - 'zscore': Z-score方法
            - 'iqr': 四分位距方法
            - 'mad': 中位数绝对偏差方法（对厚尾分布更鲁棒）
        threshold: 异常值阈值
    """
    if method == 'zscore':
        z_scores = (df[col] - df[col].mean()) / df[col].std()
        outliers = z_scores.abs() > threshold
        
    elif method == 'iqr':
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = (df[col] < Q1 - threshold * IQR) | (df[col] > Q3 + threshold * IQR)
        
    elif method == 'mad':
        median = df[col].median()
        mad = np.median(np.abs(df[col] - median))
        modified_z = 0.6745 * (df[col] - median) / mad
        outliers = modified_z.abs() > threshold
    
    return outliers

def winsorize_series(series, lower=0.01, upper=0.99):
    """
    缩尾处理（Winsorization）
    将超出分位数的值替换为分位数值
    这是金融数据中最常用的异常值处理方法
    """
    lower_bound = series.quantile(lower)
    upper_bound = series.quantile(upper)
    return series.clip(lower_bound, upper_bound)

# 使用示例
print("异常值检测:")
outliers_z = detect_outliers(df, 'close', method='zscore')
outliers_iqr = detect_outliers(df, 'close', method='iqr')
outliers_mad = detect_outliers(df, 'close', method='mad')

print(f"Z-score方法检测到 {outliers_z.sum()} 个异常值")
print(f"IQR方法检测到 {outliers_iqr.sum()} 个异常值")
print(f"MAD方法检测到 {outliers_mad.sum()} 个异常值")

# 缩尾处理
df['close_winsorized'] = winsorize_series(df['close'].dropna())
```

### 5.2.2 特征标准化与归一化

在机器学习中，不同特征的量纲和范围差异很大，需要进行标准化或归一化处理。

**1. 标准化（Z-Score Standardization）**

将特征转换为均值为0、标准差为1的分布：

$$
z = \frac{x - \mu}{\sigma}
$$

其中 $\mu$ 是均值，$\sigma$ 是标准差。

**注意**：在金融时序数据中，标准化参数（均值和标准差）必须只使用训练集计算，不能使用测试集的数据。

**2. 归一化（Min-Max Normalization）**

将特征缩放到 $[0, 1]$ 范围：

$$
x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}
$$

**3. Robust Scaler**

使用中位数和四分位距进行缩放，对异常值更鲁棒：

$$
x_{robust} = \frac{x - \text{median}(x)}{\text{IQR}(x)}
$$

```python
"""
5.2.2 特征标准化与归一化
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit

class FinancialScaler:
    """
    金融数据专用的特征缩放器
    关键：只使用训练集数据拟合缩放参数
    """
    
    def __init__(self, method='standard'):
        """
        参数:
            method: 缩放方法 ('standard', 'minmax', 'robust')
        """
        self.method = method
        self.scaler = None
        self.fitted = False
    
    def fit(self, X_train):
        """使用训练集数据拟合缩放参数"""
        if self.method == 'standard':
            self.scaler = StandardScaler()
        elif self.method == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.method == 'robust':
            self.scaler = RobustScaler()
        
        self.scaler.fit(X_train)
        self.fitted = True
        return self
    
    def transform(self, X):
        """应用缩放变换"""
        if not self.fitted:
            raise ValueError("缩放器尚未拟合，请先调用fit方法")
        return self.scaler.transform(X)
    
    def fit_transform(self, X_train):
        """拟合并变换训练集"""
        self.fit(X_train)
        return self.transform(X_train)
    
    def inverse_transform(self, X_scaled):
        """逆变换（将缩放后的数据还原）"""
        if not self.fitted:
            raise ValueError("缩放器尚未拟合")
        return self.scaler.inverse_transform(X_scaled)


# 示例：正确使用时序交叉验证中的标准化
def demonstrate_scaling():
    """演示在时序数据中正确使用标准化"""
    np.random.seed(42)
    n_samples = 1000
    n_features = 5
    
    # 模拟特征数据
    X = np.random.randn(n_samples, n_features) * np.array([1, 10, 100, 0.1, 50])
    X += np.array([0, 5, 200, 0.05, -10])  # 添加不同的偏移
    
    # 时序分割
    tscv = TimeSeriesSplit(n_splits=5)
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        
        # 正确做法：只用训练集拟合
        scaler = FinancialScaler(method='standard')
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"Fold {fold+1}:")
        print(f"  训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
        print(f"  训练集缩放后均值: {X_train_scaled.mean(axis=0).round(4)}")
        print(f"  训练集缩放后标准差: {X_train_scaled.std(axis=0).round(4)}")
        print(f"  测试集缩放后均值: {X_test_scaled.mean(axis=0).round(4)}")
        print()

demonstrate_scaling()
```

### 5.2.3 技术指标特征

技术指标是最常用的量化特征，下面详细推导和实现各种技术指标。

**1. 移动平均线**

**简单移动平均线（SMA）**

SMA是最基本的移动平均线，对窗口期内的数据取等权平均：

$$
\text{SMA}_t(n) = \frac{1}{n} \sum_{i=0}^{n-1} P_{t-i}
$$

其中 $P_t$ 是第 $t$ 期的价格，$n$ 是窗口期。

**指数移动平均线（EMA）**

EMA赋予近期数据更大的权重，权重按指数衰减：

$$
\text{EMA}_t = \alpha \cdot P_t + (1 - \alpha) \cdot \text{EMA}_{t-1}
$$

其中平滑因子 $\alpha = \frac{2}{n+1}$，$n$ 是等效窗口期。

EMA的递归展开：

$$
\text{EMA}_t = \alpha P_t + \alpha(1-\alpha) P_{t-1} + \alpha(1-\alpha)^2 P_{t-2} + \cdots
$$

可以看到，越远期的数据权重越小，呈指数衰减。

**加权移动平均线（WMA）**

WMA赋予线性递减的权重：

$$
\text{WMA}_t(n) = \frac{\sum_{i=0}^{n-1} (n-i) \cdot P_{t-i}}{\sum_{i=0}^{n-1} (n-i)} = \frac{\sum_{i=0}^{n-1} (n-i) \cdot P_{t-i}}{\frac{n(n+1)}{2}}
$$

```python
"""
5.2.3 技术指标特征完整实现
"""
import numpy as np
import pandas as pd

def calculate_sma(series, window):
    """简单移动平均线"""
    return series.rolling(window=window, min_periods=1).mean()

def calculate_ema(series, span):
    """指数移动平均线"""
    return series.ewm(span=span, adjust=False).mean()

def calculate_wma(series, window):
    """加权移动平均线"""
    weights = np.arange(1, window + 1)
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: np.dot(x, weights[-len(x):]) / weights[-len(x):].sum(),
        raw=True
    )

# 示例
np.random.seed(42)
prices = pd.Series(100 + np.cumsum(np.random.normal(0, 1, 100)))

sma_20 = calculate_sma(prices, 20)
ema_20 = calculate_ema(prices, 20)
wma_20 = calculate_wma(prices, 20)

print("移动平均线对比（最后5个值）:")
result = pd.DataFrame({
    'Price': prices.tail(5),
    'SMA(20)': sma_20.tail(5),
    'EMA(20)': ema_20.tail(5),
    'WMA(20)': wma_20.tail(5)
})
print(result.round(2))
```

**2. MACD（Moving Average Convergence Divergence）**

MACD是最经典的技术指标之一，由Gerald Appel于1979年提出。

**计算公式：**

$$
\text{MACD线} = \text{EMA}_{12} - \text{EMA}_{26}
$$

$$
\text{信号线} = \text{EMA}_9(\text{MACD线})
$$

$$
\text{MACD柱} = \text{MACD线} - \text{信号线}
$$

**交易信号：**
- MACD线上穿信号线：买入信号（金叉）
- MACD线下穿信号线：卖出信号（死叉）

```python
def calculate_macd(prices, fast=12, slow=26, signal=9):
    """
    计算MACD指标
    
    参数:
        prices: 价格序列
        fast: 快线EMA周期（默认12）
        slow: 慢线EMA周期（默认26）
        signal: 信号线EMA周期（默认9）
    返回:
        DataFrame包含MACD线、信号线、MACD柱
    """
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    macd_histogram = macd_line - signal_line
    
    return pd.DataFrame({
        'MACD': macd_line,
        'Signal': signal_line,
        'Histogram': macd_histogram
    })

# 使用示例
macd = calculate_macd(prices)
print("\nMACD指标（最后5个值）:")
print(macd.tail(5).round(4))
```

**3. RSI（Relative Strength Index）**

RSI由J. Welles Wilder于1978年提出，衡量价格变动的速度和幅度，取值范围为 $[0, 100]$。

**计算公式：**

$$
\text{RS}_t = \frac{\text{平均涨幅}_t}{\text{平均跌幅}_t}
$$

$$
\text{RSI}_t = 100 - \frac{100}{1 + \text{RS}_t} = 100 \times \frac{\text{平均涨幅}_t}{\text{平均涨幅}_t + \text{平均跌幅}_t}
$$

其中，使用指数移动平均计算平均涨跌幅：

$$
\text{平均涨幅}_t = \frac{(n-1) \times \text{平均涨幅}_{t-1} + \text{当前涨幅}}{n}
$$

$$
\text{平均跌幅}_t = \frac{(n-1) \times \text{平均跌幅}_{t-1} + \text{当前跌幅}}{n}
$$

**解读：**
- RSI > 70：超买区域（可能回调）
- RSI < 30：超卖区域（可能反弹）

```python
def calculate_rsi(prices, period=14):
    """
    计算RSI指标
    
    参数:
        prices: 价格序列
        period: RSI周期（默认14）
    返回:
        RSI序列
    """
    delta = prices.diff()
    
    # 分离涨跌
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    
    # 使用EMA计算平均涨跌幅
    avg_gain = calculate_ema(gain, period)
    avg_loss = calculate_ema(loss, period)
    
    # 计算RS和RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

# 使用示例
rsi = calculate_rsi(prices)
print("\nRSI指标（最后5个值）:")
print(rsi.tail(5).round(2))
```

**4. 布林带（Bollinger Bands）**

布林带由John Bollinger于1980年代提出，由三条线组成：

$$
\text{中轨} = \text{SMA}(n)
$$

$$
\text{上轨} = \text{SMA}(n) + k \times \sigma(n)
$$

$$
\text{下轨} = \text{SMA}(n) - k \times \sigma(n)
$$

其中 $\sigma(n)$ 是 $n$ 期收益率的标准差，$k$ 通常取2。

**布林带宽度（Bandwidth）：**

$$
\text{BW} = \frac{\text{上轨} - \text{下轨}}{\text{中轨}}
$$

**%B指标：**

$$
\%B = \frac{P - \text{下轨}}{\text{上轨} - \text{下轨}}
$$

```python
def calculate_bollinger_bands(prices, window=20, num_std=2):
    """
    计算布林带
    
    参数:
        prices: 价格序列
        window: 移动平均窗口
        num_std: 标准差倍数
    返回:
        DataFrame包含上轨、中轨、下轨、带宽、%B
    """
    middle = calculate_sma(prices, window)
    std = prices.rolling(window=window, min_periods=1).std()
    
    upper = middle + num_std * std
    lower = middle - num_std * std
    
    bandwidth = (upper - lower) / middle
    pct_b = (prices - lower) / (upper - lower)
    
    return pd.DataFrame({
        'Upper': upper,
        'Middle': middle,
        'Lower': lower,
        'Bandwidth': bandwidth,
        'PctB': pct_b
    })

# 使用示例
bb = calculate_bollinger_bands(prices)
print("\n布林带（最后5个值）:")
print(bb.tail(5).round(4))
```

**5. ATR（Average True Range）**

ATR由Welles Wilder提出，衡量市场波动性。

**True Range的定义：**

$$
\text{TR}_t = \max\left(
\begin{cases}
H_t - L_t \\
|H_t - C_{t-1}| \\
|L_t - C_{t-1}|
\end{cases}
\right)
$$

其中 $H_t$、$L_t$ 是当日最高价和最低价，$C_{t-1}$ 是前一日收盘价。

**ATR的计算：**

$$
\text{ATR}_t = \frac{(n-1) \times \text{ATR}_{t-1} + \text{TR}_t}{n}
$$

```python
def calculate_atr(high, low, close, period=14):
    """
    计算ATR指标
    
    参数:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        period: ATR周期
    """
    # 计算True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # 使用EMA计算ATR
    atr = calculate_ema(tr, period)
    
    return atr

# 示例
np.random.seed(42)
high = prices + np.abs(np.random.normal(0, 0.5, len(prices)))
low = prices - np.abs(np.random.normal(0, 0.5, len(prices)))

atr = calculate_atr(high, low, prices)
print("\nATR指标（最后5个值）:")
print(atr.tail(5).round(4))
```

**6. OBV（On-Balance Volume）**

OBV由Joseph Granville提出，基于成交量与价格变化的关系：

$$
\text{OBV}_t = \begin{cases}
\text{OBV}_{t-1} + V_t & \text{if } P_t > P_{t-1} \\
\text{OBV}_{t-1} - V_t & \text{if } P_t < P_{t-1} \\
\text{OBV}_{t-1} & \text{if } P_t = P_{t-1}
\end{cases}
$$

```python
def calculate_obv(prices, volumes):
    """
    计算OBV指标
    
    参数:
        prices: 收盘价序列
        volumes: 成交量序列
    """
    direction = np.sign(prices.diff())
    obv = (direction * volumes).fillna(0).cumsum()
    return obv

# 示例
volumes = pd.Series(np.random.randint(100000, 1000000, len(prices)).astype(float))
obv = calculate_obv(prices, volumes)
print("\nOBV指标（最后5个值）:")
print(obv.tail(5).round(0))
```

### 5.2.4 基本面因子

基本面因子是量化投资中另一类重要特征，来源于公司的财务报表数据。

**1. 估值因子**

| 因子 | 公式 | 含义 |
|------|------|------|
| PE（市盈率） | $\text{PE} = \frac{P}{\text{EPS}}$ | 每股收益的倍数，越低越"便宜" |
| PB（市净率） | $\text{PB} = \frac{P}{\text{BVPS}}$ | 每股净资产的倍数 |
| PS（市销率） | $\text{PS} = \frac{P}{\text{SPS}}$ | 每股销售额的倍数 |
| EV/EBITDA | $\text{EV/EBITDA} = \frac{\text{企业价值}}{\text{EBITDA}}$ | 企业价值相对经营利润 |
| 股息率 | $\text{DY} = \frac{DPS}{P}$ | 每年分红占股价的比例 |

**2. 成长因子**

| 因子 | 公式 | 含义 |
|------|------|------|
| ROE（净资产收益率） | $\text{ROE} = \frac{\text{净利润}}{\text{股东权益}}$ | 衡量盈利效率 |
| ROA（总资产收益率） | $\text{ROA} = \frac{\text{净利润}}{\text{总资产}}$ | 衡量资产利用效率 |
| 营收增速 | $\text{RevGrowth} = \frac{\text{Rev}_t - \text{Rev}_{t-1}}{\text{Rev}_{t-1}}$ | 营业收入同比增长率 |
| 净利润增速 | $\text{NetProfitGrowth} = \frac{\text{NP}_t - \text{NP}_{t-1}}{\text{NP}_{t-1}}$ | 净利润同比增长率 |

**3. 质量因子**

| 因子 | 公式 | 含义 |
|------|------|------|
| 资产负债率 | $\text{DebtRatio} = \frac{\text{总负债}}{\text{总资产}}$ | 衡量杠杆水平 |
| 流动比率 | $\text{CurrentRatio} = \frac{\text{流动资产}}{\text{流动负债}}$ | 短期偿债能力 |
| 经营现金流/净利润 | $\text{OCF/NP} = \frac{\text{经营现金流}}{\text{净利润}}$ | 盈利质量 |
| 应收账款周转率 | $\text{ARTR} = \frac{\text{营收}}{\text{平均应收账款}}$ | 营收回收效率 |

```python
"""
5.2.4 基本面因子计算
"""
import numpy as np
import pandas as pd

def calculate_fundamental_factors(df):
    """
    计算基本面因子
    
    参数:
        df: 包含基本面数据的DataFrame，需要以下列:
            - close: 股价
            - eps: 每股收益
            - bvps: 每股净资产
            - sales_per_share: 每股销售额
            - net_income: 净利润
            - total_equity: 股东权益
            - total_assets: 总资产
            - total_liabilities: 总负债
            - revenue: 营业收入
            - operating_cash_flow: 经营现金流
            - dps: 每股股息
    返回:
        因子DataFrame
    """
    factors = pd.DataFrame()
    
    # 估值因子
    factors['PE'] = df['close'] / df['eps']
    factors['PB'] = df['close'] / df['bvps']
    factors['PS'] = df['close'] / df['sales_per_share']
    factors['DividendYield'] = df['dps'] / df['close']
    
    # 成长因子
    factors['ROE'] = df['net_income'] / df['total_equity']
    factors['ROA'] = df['net_income'] / df['total_assets']
    
    # 营收增速（需要同比数据）
    if 'revenue_prev' in df.columns:
        factors['RevenueGrowth'] = (df['revenue'] - df['revenue_prev']) / df['revenue_prev']
    
    # 净利润增速
    if 'net_income_prev' in df.columns:
        factors['ProfitGrowth'] = (df['net_income'] - df['net_income_prev']) / df['net_income_prev']
    
    # 质量因子
    factors['DebtRatio'] = df['total_liabilities'] / df['total_assets']
    factors['OCF_to_NetIncome'] = df['operating_cash_flow'] / df['net_income']
    
    return factors

# 示例：模拟基本面数据
np.random.seed(42)
n_stocks = 50

fundamental_data = pd.DataFrame({
    'stock_id': [f'STK_{i:03d}' for i in range(n_stocks)],
    'close': np.random.uniform(10, 100, n_stocks),
    'eps': np.random.uniform(0.5, 5, n_stocks),
    'bvps': np.random.uniform(3, 30, n_stocks),
    'sales_per_share': np.random.uniform(5, 50, n_stocks),
    'net_income': np.random.uniform(1e8, 1e10, n_stocks),
    'total_equity': np.random.uniform(5e8, 5e10, n_stocks),
    'total_assets': np.random.uniform(1e9, 1e11, n_stocks),
    'total_liabilities': np.random.uniform(2e8, 5e10, n_stocks),
    'revenue': np.random.uniform(5e8, 5e10, n_stocks),
    'operating_cash_flow': np.random.uniform(1e8, 8e9, n_stocks),
    'dps': np.random.uniform(0.1, 3, n_stocks)
})

factors = calculate_fundamental_factors(fundamental_data)
print("基本面因子统计摘要:")
print(factors.describe().round(4))
```

### 5.2.5 另类数据特征

另类数据（Alternative Data）是指非传统金融数据源的信息，近年来在量化投资中越来越重要。

**1. 另类数据类型**

| 类型 | 示例 | 特征构建方法 |
|------|------|-------------|
| 卫星图像 | 停车场车辆数、油罐阴影面积 | 图像识别提取指标 |
| 网络爬虫 | 新闻情感、社交媒体热度 | NLP情感分析 |
| 信用卡数据 | 消费者支出趋势 | 聚类、趋势分析 |
| 供应链数据 | 进出口量、物流活跃度 | 时序特征 |
| 招聘数据 | 职位发布数量、薪资水平 | 增长率、趋势 |
| 天气数据 | 温度、降水量 | 对农产品的影响因子 |
| 地理位置数据 | 零售店客流量 | 异常检测 |

**2. 新闻情感特征**

```python
"""
5.2.5 另类数据特征：新闻情感分析
使用简单的词典方法计算情感得分
"""
import numpy as np
import pandas as pd
import re

# 简单的金融情感词典
POSITIVE_WORDS = {
    '增长', '上涨', '突破', '利好', '盈利', '超预期', '创新高', '强势',
    '增长', '提升', '优化', '改善', '回升', '反弹', '大涨', '涨停',
    '增持', '回购', '分红', '降本增效', '转型升级', '市场份额', '订单'
}

NEGATIVE_WORDS = {
    '下跌', '亏损', '下滑', '风险', '预警', '减持', '跌停', '暴跌',
    '下降', '恶化', '萎缩', '低迷', '疲软', '回调', '震荡', '不确定性',
    '债务', '违约', '监管', '处罚', '退市', '减值', '商誉', '质押'
}

def calculate_sentiment_score(text):
    """
    计算文本的情感得分
    返回: 情感得分 [-1, 1]
    """
    if pd.isna(text):
        return 0.0
    
    # 简单分词（按字符匹配）
    positive_count = sum(1 for word in POSITIVE_WORDS if word in str(text))
    negative_count = sum(1 for word in NEGATIVE_WORDS if word in str(text))
    
    total = positive_count + negative_count
    if total == 0:
        return 0.0
    
    return (positive_count - negative_count) / total

# 示例
news_data = pd.DataFrame({
    'date': pd.date_range('2023-01-01', periods=10),
    'headline': [
        '某公司净利润同比增长30%，超市场预期',
        '行业龙头发布业绩预警，预计全年亏损',
        '央行降准释放流动性，市场情绪回暖',
        '某公司大股东减持，股价承压',
        '新能源汽车销量创新高，产业链受益',
        '监管层出台新规，部分业务面临调整',
        '某公司获得重大订单，合同金额超10亿',
        '原材料价格上涨，制造业利润空间收窄',
        '某公司宣布回购计划，彰显发展信心',
        '全球经济放缓担忧加剧，市场避险情绪升温'
    ]
})

news_data['sentiment'] = news_data['headline'].apply(calculate_sentiment_score)
print("新闻情感分析:")
for _, row in news_data.iterrows():
    print(f"  [{row['sentiment']:+.2f}] {row['headline'][:30]}...")
```

### 5.2.6 特征选择方法

特征选择是从大量候选特征中选出最有预测力的特征子集，是防止过拟合的关键步骤。

**1. 相关性过滤**

移除与目标变量相关性过低的特征，以及特征之间高度相关的冗余特征。

```python
"""
5.2.6 特征选择方法
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest, f_regression, f_classif, RFE, SelectFromModel
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def correlation_filter(X, y, threshold_corr=0.01, threshold_inter=0.8):
    """
    基于相关性的特征过滤
    
    步骤:
    1. 移除与目标变量相关性过低的特征
    2. 移除特征间高度相关的冗余特征
    
    参数:
        X: 特征矩阵
        y: 目标变量
        threshold_corr: 与目标变量的最低相关系数阈值
        threshold_inter: 特征间最高相关系数阈值
    """
    # 步骤1：计算与目标变量的相关性
    corr_with_target = X.corrwith(y).abs()
    selected_features = corr_with_target[corr_with_target >= threshold_corr].index.tolist()
    
    print(f"步骤1: 与目标变量相关性 >= {threshold_corr}的特征: {len(selected_features)}")
    
    # 步骤2：移除高度相关的冗余特征
    if len(selected_features) > 1:
        corr_matrix = X[selected_features].corr().abs()
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        to_drop = [col for col in upper_triangle.columns 
                   if any(upper_triangle[col] > threshold_inter)]
        
        selected_features = [f for f in selected_features if f not in to_drop]
        print(f"步骤2: 移除{len(to_drop)}个高度相关特征后剩余: {len(selected_features)}")
    
    return selected_features
```

**2. 递归特征消除（RFE）**

RFE通过递归地训练模型并移除最不重要的特征来进行特征选择。

```python
def rfe_feature_selection(X, y, n_features=10, model=None):
    """
    递归特征消除（RFE）
    
    原理:
    1. 用所有特征训练模型
    2. 根据特征重要性排序
    3. 移除最不重要的特征
    4. 重复直到达到目标特征数
    
    参数:
        X: 特征矩阵
        y: 目标变量
        n_features: 目标特征数量
        model: 使用的模型（默认随机森林）
    """
    if model is None:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rfe = RFE(estimator=model, n_features_to_select=n_features, step=1)
    rfe.fit(X_scaled, y)
    
    selected_features = X.columns[rfe.support_].tolist()
    feature_ranking = pd.DataFrame({
        'Feature': X.columns,
        'Ranking': rfe.ranking_
    }).sort_values('Ranking')
    
    print(f"RFE选择的特征 (Top {n_features}):")
    for f in selected_features:
        print(f"  - {f}")
    
    return selected_features, feature_ranking
```

**3. LASSO特征选择**

LASSO回归通过L1正则化自动将不重要的特征系数压缩为零。

```python
def lasso_feature_selection(X, y, alpha=0.01):
    """
    LASSO特征选择
    
    LASSO目标函数:
    min ||y - Xw||^2 + alpha * ||w||_1
    
    L1正则化使得部分系数恰好为零，从而实现特征选择
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    lasso = Lasso(alpha=alpha, random_state=42, max_iter=10000)
    lasso.fit(X_scaled, y)
    
    # 获取非零系数的特征
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': lasso.coef_,
        'Abs_Coefficient': np.abs(lasso.coef_)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    selected_features = coef_df[coef_df['Coefficient'] != 0]['Feature'].tolist()
    
    print(f"LASSO选择的特征 (alpha={alpha}): {len(selected_features)}")
    print(coef_df[coef_df['Coefficient'] != 0].to_string(index=False))
    
    return selected_features, coef_df
```

**4. 基于树模型的特征重要性**

```python
def tree_feature_importance(X, y, task='regression', top_n=15):
    """
    基于树模型的特征重要性
    
    使用随机森林计算特征重要性
    重要性基于不纯度减少（Gini Importance）或排列重要性
    """
    if task == 'regression':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    model.fit(X, y)
    
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"特征重要性排名 (Top {top_n}):")
    print(importance_df.head(top_n).to_string(index=False))
    
    return importance_df
```

### 5.2.7 Python完整实现特征工程管道

```python
"""
5.2.7 完整特征工程管道
将数据清洗、特征构建、特征选择整合为一个可复用的管道
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class TechnicalIndicatorTransformer(BaseEstimator, TransformerMixin):
    """技术指标特征生成器"""
    
    def __init__(self, sma_windows=[5, 10, 20, 60],
                 ema_windows=[12, 26],
                 rsi_period=14,
                 bb_window=20,
                 atr_period=14,
                 include_returns=True,
                 return_periods=[1, 5, 10, 20]):
        self.sma_windows = sma_windows
        self.ema_windows = ema_windows
        self.rsi_period = rsi_period
        self.bb_window = bb_window
        self.atr_period = atr_period
        self.include_returns = include_returns
        self.return_periods = return_periods
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        """
        X: DataFrame，需包含 'open', 'high', 'low', 'close', 'volume' 列
        """
        features = pd.DataFrame(index=X.index)
        
        # 收益率特征
        if self.include_returns:
            for period in self.return_periods:
                features[f'return_{period}d'] = X['close'].pct_change(period)
        
        # SMA特征
        for window in self.sma_windows:
            features[f'sma_{window}'] = X['close'].rolling(window).mean()
            features[f'price_to_sma_{window}'] = X['close'] / features[f'sma_{window}'] - 1
        
        # EMA特征
        for window in self.ema_windows:
            features[f'ema_{window}'] = X['close'].ewm(span=window).mean()
            features[f'price_to_ema_{window}'] = X['close'] / features[f'ema_{window}'] - 1
        
        # MACD特征
        ema_12 = X['close'].ewm(span=12).mean()
        ema_26 = X['close'].ewm(span=26).mean()
        features['macd'] = ema_12 - ema_26
        features['macd_signal'] = features['macd'].ewm(span=9).mean()
        features['macd_hist'] = features['macd'] - features['macd_signal']
        
        # RSI特征
        delta = X['close'].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/self.rsi_period).mean()
        avg_loss = loss.ewm(alpha=1/self.rsi_period).mean()
        features['rsi'] = 100 - (100 / (1 + avg_gain / avg_loss))
        
        # 布林带特征
        bb_mid = X['close'].rolling(self.bb_window).mean()
        bb_std = X['close'].rolling(self.bb_window).std()
        features['bb_upper'] = bb_mid + 2 * bb_std
        features['bb_lower'] = bb_mid - 2 * bb_std
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / bb_mid
        features['bb_pct_b'] = (X['close'] - features['bb_lower']) / \
                                (features['bb_upper'] - features['bb_lower'])
        
        # ATR特征
        tr = pd.concat([
            X['high'] - X['low'],
            (X['high'] - X['close'].shift(1)).abs(),
            (X['low'] - X['close'].shift(1)).abs()
        ], axis=1).max(axis=1)
        features['atr'] = tr.ewm(span=self.atr_period).mean()
        features['atr_ratio'] = features['atr'] / X['close']
        
        # 成交量特征
        features['volume_sma_20'] = X['volume'].rolling(20).mean()
        features['volume_ratio'] = X['volume'] / features['volume_sma_20']
        
        # OBV特征
        direction = np.sign(X['close'].diff())
        features['obv'] = (direction * X['volume']).fillna(0).cumsum()
        features['obv_sma_20'] = features['obv'].rolling(20).mean()
        features['obv_ratio'] = features['obv'] / features['obv_sma_20']
        
        # 波动率特征
        for window in [5, 10, 20, 60]:
            features[f'volatility_{window}d'] = X['close'].pct_change().rolling(window).std() * np.sqrt(252)
        
        # 高低价差特征
        features['high_low_range'] = (X['high'] - X['low']) / X['close']
        features['close_open_range'] = (X['close'] - X['open']) / X['open']
        
        return features


class FeatureSelector(BaseEstimator, TransformerMixin):
    """特征选择器"""
    
    def __init__(self, method='correlation', n_features=20, 
                 corr_threshold=0.01, inter_corr_threshold=0.8):
        self.method = method
        self.n_features = n_features
        self.corr_threshold = corr_threshold
        self.inter_corr_threshold = inter_corr_threshold
        self.selected_features_ = None
    
    def fit(self, X, y=None):
        if y is None:
            self.selected_features_ = X.columns.tolist()
            return self
        
        if self.method == 'correlation':
            corr_with_target = X.corrwith(y).abs()
            self.selected_features_ = corr_with_target.nlargest(self.n_features).index.tolist()
        
        elif self.method == 'tree':
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X, y)
            importance = pd.Series(model.feature_importances_, index=X.columns)
            self.selected_features_ = importance.nlargest(self.n_features).index.tolist()
        
        elif self.method == 'lasso':
            from sklearn.linear_model import Lasso
            model = Lasso(alpha=0.01, random_state=42, max_iter=10000)
            model.fit(X, y)
            coef = pd.Series(np.abs(model.coef_), index=X.columns)
            self.selected_features_ = coef[coef > 0].nlargest(self.n_features).index.tolist()
        
        return self
    
    def transform(self, X):
        if self.selected_features_ is None:
            return X
        return X[self.selected_features_]


def build_feature_pipeline(selector_method='tree', n_features=20):
    """
    构建完整的特征工程管道
    
    参数:
        selector_method: 特征选择方法 ('correlation', 'tree', 'lasso')
        n_features: 最终保留的特征数量
    """
    pipeline = Pipeline([
        ('technical_indicators', TechnicalIndicatorTransformer()),
        ('scaler', StandardScaler()),
        ('feature_selector', FeatureSelector(method=selector_method, n_features=n_features))
    ])
    
    return pipeline


# ============================================================
# 使用示例
# ============================================================
if __name__ == '__main__':
    # 生成模拟数据
    np.random.seed(42)
    n_days = 500
    
    dates = pd.bdate_range('2022-01-01', periods=n_days)
    base_price = 100
    returns = np.random.normal(0.0005, 0.02, n_days)
    prices = base_price * np.cumprod(1 + returns)
    
    ohlcv = pd.DataFrame({
        'open': prices * (1 + np.random.normal(0, 0.005, n_days)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.01, n_days))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.01, n_days))),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, n_days).astype(float)
    }, index=dates)
    
    # 构建标签（未来5日收益率）
    labels = ohlcv['close'].pct_change(5).shift(-5)
    
    # 构建特征
    print("=" * 60)
    print("特征工程管道演示")
    print("=" * 60)
    
    # 只生成特征（不选择）
    tech_transformer = TechnicalIndicatorTransformer()
    features = tech_transformer.fit_transform(ohlcv)
    
    print(f"\n生成的特征数量: {len(features.columns)}")
    print(f"特征列表:")
    for i, col in enumerate(features.columns):
        print(f"  {i+1:2d}. {col}")
    
    # 移除NaN行
    valid_mask = ~features.isnull().any(axis=1) & ~labels.isnull()
    X_clean = features[valid_mask]
    y_clean = labels[valid_mask]
    
    print(f"\n有效样本数: {len(X_clean)}")
    print(f"特征数: {len(X_clean.columns)}")
```

### 5.2.8 练习题

**练习1：** 编写一个函数，计算Hull移动平均线（HMA），其公式为：
$$
\text{HMA} = \text{WMA}(2 \times \text{WMA}(n/2) - \text{WMA}(n), \sqrt{n})
$$
并比较HMA与SMA在滞后性方面的差异。

**练习2：** 使用模拟的OHLCV数据，计算以下特征并分析它们与未来5日收益率的相关性：
- RSI(14)
- MACD柱
- 布林带%B
- 成交量比率
- 5日波动率

**练习3：** 实现一个基于排列重要性（Permutation Importance）的特征选择方法，并与基于不纯度的重要性进行对比。

**练习4：** 解释为什么在金融数据中，特征标准化时必须只用训练集的统计量？如果在标准化时使用了测试集数据，会导致什么问题？

**练习5：** 实现一个完整的特征工程管道，包括：
- 数据清洗（处理缺失值和异常值）
- 技术指标计算（至少10个特征）
- 特征标准化
- 特征选择（使用至少两种方法）
- 最终输出选定的特征矩阵

### 5.2.9 练习题参考答案

**练习1参考答案：**

```python
import numpy as np
import pandas as pd

def calculate_hma(prices, period=20):
    """
    Hull移动平均线（HMA）
    
    HMA几乎消除了滞后性，同时保持了平滑性
    
    公式:
    HMA = WMA(2 * WMA(n/2) - WMA(n), sqrt(n))
    """
    half_period = int(period / 2)
    sqrt_period = int(np.sqrt(period))
    
    # 第一步：计算半周期WMA
    wma_half = calculate_wma(prices, half_period)
    
    # 第二步：计算全周期WMA
    wma_full = calculate_wma(prices, period)
    
    # 第三步：计算差值的WMA
    diff = 2 * wma_half - wma_full
    hma = calculate_wma(diff, sqrt_period)
    
    return hma

def calculate_wma(series, window):
    """加权移动平均线"""
    weights = np.arange(1, window + 1)
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: np.dot(x, weights[-len(x):]) / weights[-len(x):].sum(),
        raw=True
    )

# 比较滞后性
np.random.seed(42)
n = 200
trend = np.linspace(0, 10, n)
prices = 100 + trend + np.random.normal(0, 1, n)
prices = pd.Series(prices)

hma_20 = calculate_hma(prices, 20)
sma_20 = calculate_sma(prices, 20)

# 计算与原始价格的交叉相关系数
def cross_correlation(series1, series2, max_lag=10):
    """计算交叉相关系数"""
    correlations = []
    for lag in range(-max_lag, max_lag + 1):
        corr = series1.corr(series2.shift(lag))
        correlations.append((lag, corr))
    return correlations

print("SMA(20) 最大相关性的滞后:", 
      max(cross_correlation(prices, sma_20), key=lambda x: x[1])[0])
print("HMA(20) 最大相关性的滞后:", 
      max(cross_correlation(prices, hma_20), key=lambda x: x[1])[0])
print("\nHMA的滞后性明显小于SMA，这正是HMA的优势所在。")
```

**练习2参考答案：**

```python
import numpy as np
import pandas as pd

np.random.seed(42)
n_days = 500
prices = pd.Series(100 * np.cumprod(1 + np.random.normal(0.0005, 0.02, n_days)))
volumes = pd.Series(np.random.randint(1e6, 1e7, n_days).astype(float))
high = prices * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
low = prices * (1 - np.abs(np.random.normal(0, 0.01, n_days)))

# 计算特征
rsi = calculate_rsi(prices, 14)
macd = calculate_macd(prices)
bb = calculate_bollinger_bands(prices, 20)
vol_ratio = volumes / volumes.rolling(20).mean()
volatility_5d = prices.pct_change().rolling(5).std() * np.sqrt(252)

# 标签
labels = prices.pct_change(5).shift(-5)

# 相关性分析
features_df = pd.DataFrame({
    'RSI(14)': rsi,
    'MACD_Hist': macd['Histogram'],
    'BB_PctB': bb['PctB'],
    'Volume_Ratio': vol_ratio,
    'Vol_5D': volatility_5d
})

correlations = features_df.corrwith(labels)
print("各特征与未来5日收益率的相关系数:")
print(correlations.sort_values(key=abs, ascending=False).round(4))
```

**练习3参考答案：**

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

def compare_importance_methods(X, y):
    """比较不纯度重要性和排列重要性"""
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    # 方法1：不纯度重要性（Gini Importance）
    impurity_importance = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    
    # 方法2：排列重要性
    perm_result = permutation_importance(
        model, X, y, n_repeats=10, random_state=42, n_jobs=-1
    )
    permutation_importance_series = pd.Series(
        perm_result.importances_mean, index=X.columns
    ).sort_values(ascending=False)
    
    # 对比
    comparison = pd.DataFrame({
        'Impurity_Importance': impurity_importance,
        'Permutation_Importance': permutation_importance_series
    }).sort_values('Permutation_Importance', ascending=False)
    
    print("特征重要性对比:")
    print(comparison.round(4))
    print("\n注：排列重要性更可靠，因为它衡量的是特征对模型预测的实际贡献，")
    print("    而不纯度重要性偏向于高基数特征。")

# 使用上面的特征数据进行比较
```

**练习4参考答案：**

在金融数据中，标准化时只用训练集的统计量（均值和标准差）是至关重要的，原因如下：

1. **信息泄漏**：如果使用测试集数据计算均值和标准差，就相当于让模型"看到了"测试集的分布信息。在实盘中，未来的数据分布是未知的。

2. **分布漂移**：金融数据的分布随时间变化（非平稳性）。如果用全量数据的统计量标准化，相当于假设分布不变，这与金融现实矛盾。

3. **过拟合风险**：使用测试集信息会导致模型在测试集上表现虚高，但实盘表现差。

数学解释：假设标准化使用全量数据的均值 $\mu_{all}$ 和标准差 $\sigma_{all}$，则测试集的标准化值：

$$
z_{test} = \frac{x_{test} - \mu_{all}}{\sigma_{all}}
$$

其中 $\mu_{all}$ 和 $\sigma_{all}$ 包含了测试集的信息。正确做法是：

$$
z_{test} = \frac{x_{test} - \mu_{train}}{\sigma_{train}}
$$

**练习5参考答案：**

```python
"""
练习5：完整特征工程管道
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor

# 1. 数据清洗
def clean_data(df):
    """数据清洗"""
    # 处理缺失值
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    # 处理异常值（缩尾处理）
    for col in df.select_dtypes(include=[np.number]).columns:
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(lower, upper)
    
    return df

# 2. 特征计算
def compute_features(df):
    """计算技术指标特征"""
    features = pd.DataFrame(index=df.index)
    
    # 收益率
    for p in [1, 5, 10, 20]:
        features[f'ret_{p}d'] = df['close'].pct_change(p)
    
    # SMA偏离度
    for w in [5, 10, 20, 60]:
        sma = df['close'].rolling(w).mean()
        features[f'sma_dev_{w}'] = df['close'] / sma - 1
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=14).mean()
    avg_loss = loss.ewm(span=14).mean()
    features['rsi'] = 100 - (100 / (1 + avg_gain / avg_loss))
    
    # MACD
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    features['macd'] = ema12 - ema26
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    
    # 布林带
    bb_mid = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    features['bb_pctb'] = (df['close'] - bb_mid + 2*bb_std) / (4*bb_std)
    
    # 波动率
    for w in [5, 20]:
        features[f'vol_{w}d'] = df['close'].pct_change().rolling(w).std() * np.sqrt(252)
    
    # 成交量
    features['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    
    return features

# 3. 完整管道
def full_feature_pipeline(ohlcv, labels, train_ratio=0.8):
    """完整的特征工程管道"""
    # 数据清洗
    ohlcv_clean = clean_data(ohlcv)
    
    # 特征计算
    features = compute_features(ohlcv_clean)
    
    # 移除NaN
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X = features[valid]
    y = labels[valid]
    
    # 时序分割
    split_idx = int(len(X) * train_ratio)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # 标准化（只用训练集）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 方法1：相关性选择
    selector1 = SelectKBest(f_regression, k=10)
    X_train_sel1 = selector1.fit_transform(X_train_scaled, y_train)
    selected1 = X.columns[selector1.get_support()].tolist()
    
    # 方法2：树模型重要性选择
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    importance = pd.Series(rf.feature_importances_, index=X.columns)
    selected2 = importance.nlargest(10).index.tolist()
    
    print("方法1（相关性）选择的特征:", selected1)
    print("\n方法2（树模型）选择的特征:", selected2)
    print("\n两种方法都选中的特征:", list(set(selected1) & set(selected2)))
    
    return X_train_scaled, X_test_scaled, y_train, y_test, selected1, selected2
```

---

## 5.3 线性模型

### 5.3.1 线性回归

线性回归是最基本的监督学习方法，也是理解更复杂模型的基础。

**1. 数学推导（最小二乘法）**

给定训练数据 $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$，其中 $\mathbf{x}_i \in \mathbb{R}^p$ 是特征向量，$y_i \in \mathbb{R}$ 是目标值。线性回归假设：

$$
y = \mathbf{w}^T \mathbf{x} + b + \epsilon
$$

其中 $\mathbf{w} \in \mathbb{R}^p$ 是权重向量，$b \in \mathbb{R}$ 是偏置项，$\epsilon$ 是误差项。

为简化推导，将偏置项纳入权重向量：令 $\tilde{\mathbf{x}} = [1, x_1, x_2, \ldots, x_p]^T$，$\tilde{\mathbf{w}} = [b, w_1, w_2, \ldots, w_p]^T$，则：

$$
y = \tilde{\mathbf{w}}^T \tilde{\mathbf{x}} + \epsilon
$$

写成矩阵形式：

$$
\mathbf{y} = \mathbf{X}\mathbf{w} + \boldsymbol{\epsilon}
$$

其中 $\mathbf{X} \in \mathbb{R}^{N \times (p+1)}$，$\mathbf{y} \in \mathbb{R}^N$，$\boldsymbol{\epsilon} \in \mathbb{R}^N$。

**最小二乘法目标函数：**

$$
\mathcal{L}(\mathbf{w}) = \frac{1}{2N} \sum_{i=1}^{N} (y_i - \mathbf{w}^T \mathbf{x}_i)^2 = \frac{1}{2N} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2
$$

**求解：**

对 $\mathbf{w}$ 求导并令其为零：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = -\frac{1}{N} \mathbf{X}^T (\mathbf{y} - \mathbf{X}\mathbf{w}) = \mathbf{0}
$$

整理得到**正规方程（Normal Equation）**：

$$
\mathbf{X}^T \mathbf{X} \mathbf{w} = \mathbf{X}^T \mathbf{y}
$$

当 $\mathbf{X}^T \mathbf{X}$ 可逆时：

$$
\hat{\mathbf{w}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}
$$

**概率解释（高斯噪声假设）：**

假设 $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$，则：

$$
P(y_i | \mathbf{x}_i, \mathbf{w}) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(y_i - \mathbf{w}^T \mathbf{x}_i)^2}{2\sigma^2}\right)
$$

最大似然估计（MLE）：

$$
\hat{\mathbf{w}}_{MLE} = \arg\max_{\mathbf{w}} \prod_{i=1}^{N} P(y_i | \mathbf{x}_i, \mathbf{w}) = \arg\min_{\mathbf{w}} \sum_{i=1}^{N} (y_i - \mathbf{w}^T \mathbf{x}_i)^2
$$

这与最小二乘法的解完全一致。

**2. 正则化：Ridge回归（L2正则化）**

当特征数量较多或特征间存在多重共线性时，$\mathbf{X}^T \mathbf{X}$ 可能接近奇异矩阵，导致估计不稳定。Ridge回归通过添加L2正则化项来解决这一问题。

**目标函数：**

$$
\mathcal{L}_{Ridge}(\mathbf{w}) = \frac{1}{2N} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \frac{\lambda}{2} \|\mathbf{w}\|^2
$$

其中 $\lambda > 0$ 是正则化强度参数。

**求解：**

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = -\frac{1}{N} \mathbf{X}^T (\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda \mathbf{w} = \mathbf{0}
$$

$$
(\mathbf{X}^T \mathbf{X} + N\lambda \mathbf{I}) \mathbf{w} = \mathbf{X}^T \mathbf{y}
$$

$$
\hat{\mathbf{w}}_{Ridge} = (\mathbf{X}^T \mathbf{X} + N\lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}
$$

由于 $N\lambda \mathbf{I}$ 的存在，$\mathbf{X}^T \mathbf{X} + N\lambda \mathbf{I}$ 始终可逆（正定矩阵），解决了多重共线性问题。

**概率解释：**

Ridge回归等价于权重的高斯先验下的最大后验估计（MAP）：

$$
\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \frac{1}{\lambda} \mathbf{I})
$$

**3. 正则化：LASSO回归（L1正则化）**

LASSO（Least Absolute Shrinkage and Selection Operator）使用L1正则化：

$$
\mathcal{L}_{LASSO}(\mathbf{w}) = \frac{1}{2N} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \lambda \|\mathbf{w}\|_1
$$

其中 $\|\mathbf{w}\|_1 = \sum_{j=1}^{p} |w_j|$。

**关键特性：稀疏性**

L1正则化倾向于产生稀疏解，即部分权重恰好为零。这使得LASSO同时具有特征选择的功能。

**几何直觉：**

L1约束 $\|\mathbf{w}\|_1 \leq t$ 对应一个菱形（diamond）区域，而L2约束 $\|\mathbf{w}\|^2 \leq t$ 对应一个圆形区域。由于菱形有"角"，等高线更容易在角上与约束区域相切，而角对应某些坐标为零的解。

**求解方法：**

LASSO没有解析解，通常使用坐标下降法（Coordinate Descent）或最小角回归（LARS）求解。

**概率解释：**

LASSO等价于权重的拉普拉斯先验下的MAP估计：

$$
w_j \sim \text{Laplace}(0, 1/\lambda)
$$

**4. Elastic Net**

Elastic Net结合了L1和L2正则化：

$$
\mathcal{L}_{EN}(\mathbf{w}) = \frac{1}{2N} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \lambda_1 \|\mathbf{w}\|_1 + \frac{\lambda_2}{2} \|\mathbf{w}\|^2
$$

通常参数化为：

$$
\mathcal{L}_{EN}(\mathbf{w}) = \frac{1}{2N} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \lambda \left(\alpha \|\mathbf{w}\|_1 + \frac{1-\alpha}{2} \|\mathbf{w}\|^2\right)
$$

其中 $\alpha \in [0, 1]$ 控制L1和L2的混合比例：
- $\alpha = 1$：纯LASSO
- $\alpha = 0$：纯Ridge
- $0 < \alpha < 1$：混合

Elastic Net的优势：
- 当特征数量 $p$ 大于样本数量 $N$ 时，LASSO最多选择 $N$ 个特征，而Elastic Net没有这个限制
- 当特征间存在高度相关组时，LASSO倾向于随机选择其中一个，而Elastic Net倾向于保留整组

**5. 在因子模型中的应用**

线性回归在量化金融中最直接的应用是**因子模型**：

$$
r_i = \alpha_i + \sum_{k=1}^{K} \beta_{ik} f_k + \epsilon_i
$$

其中：
- $r_i$ 是资产 $i$ 的收益率
- $\alpha_i$ 是资产 $i$ 的Alpha（超额收益）
- $f_k$ 是第 $k$ 个因子的收益率
- $\beta_{ik}$ 是资产 $i$ 对因子 $k$ 的暴露（loading）
- $\epsilon_i$ 是特质风险

**6. Python实现与金融应用**

```python
"""
5.3.1 线性回归完整实现与金融应用
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 从零实现线性回归
# ============================================================
class LinearRegressionFromScratch:
    """从零实现的线性回归"""
    
    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.weights = None
    
    def fit(self, X, y):
        """使用正规方程求解"""
        if self.fit_intercept:
            X = np.column_stack([np.ones(len(X)), X])
        
        # 正规方程: w = (X^T X)^{-1} X^T y
        XtX = X.T @ X
        Xty = X.T @ y
        
        # 添加小的正则化项防止奇异矩阵
        reg = 1e-10 * np.eye(XtX.shape[0])
        self.weights = np.linalg.solve(XtX + reg, Xty)
        return self
    
    def predict(self, X):
        """预测"""
        if self.fit_intercept:
            X = np.column_stack([np.ones(len(X)), X])
        return X @ self.weights
    
    @property
    def coef_(self):
        return self.weights[1:] if self.fit_intercept else self.weights
    
    @property
    def intercept_(self):
        return self.weights[0] if self.fit_intercept else 0


class RidgeRegressionFromScratch:
    """从零实现的Ridge回归"""
    
    def __init__(self, alpha=1.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.weights = None
    
    def fit(self, X, y):
        """使用正规方程求解Ridge回归"""
        if self.fit_intercept:
            X = np.column_stack([np.ones(len(X)), X])
        
        n_features = X.shape[1]
        XtX = X.T @ X
        Xty = X.T @ y
        
        # Ridge: w = (X^T X + alpha * I)^{-1} X^T y
        # 注意：不对偏置项正则化
        reg_matrix = self.alpha * np.eye(n_features)
        if self.fit_intercept:
            reg_matrix[0, 0] = 0  # 不正则化截距
        
        self.weights = np.linalg.solve(XtX + reg_matrix, Xty)
        return self
    
    def predict(self, X):
        if self.fit_intercept:
            X = np.column_stack([np.ones(len(X)), X])
        return X @ self.weights


# ============================================================
# 2. 金融应用：多因子模型
# ============================================================
def factor_model_analysis(factor_data, returns_data):
    """
    多因子模型分析
    
    参数:
        factor_data: 因子暴露矩阵 (N x K), N只股票, K个因子
        returns_data: 资产收益率矩阵 (N x T), N只股票, T个时期
    """
    # 转置：每个时间截面做回归
    # 因子模型: r_t = alpha + B * f_t + epsilon_t
    # 这里我们做截面回归：r_i = alpha_i + sum(beta_k * f_k_i) + epsilon_i
    
    n_stocks, n_factors = factor_data.shape
    
    # 对每个时间截面做回归
    alphas = []
    betas = []
    r_squared = []
    
    model = LinearRegression(fit_intercept=True)
    
    for t in range(returns_data.shape[1]):
        y = returns_data[:, t]
        X = factor_data
        
        model.fit(X, y)
        alphas.append(model.intercept_)
        betas.append(model.coef_)
        r_squared.append(model.score(X, y))
    
    return {
        'alphas': np.array(alphas),
        'betas': np.array(betas),
        'r_squared': np.array(r_squared)
    }


# ============================================================
# 3. 完整示例：使用正则化回归进行因子选股
# ============================================================
def demonstrate_linear_models():
    """演示线性回归在量化中的应用"""
    np.random.seed(42)
    
    # 模拟数据
    n_samples = 1000
    n_features = 20
    
    # 生成特征（模拟因子暴露）
    X = np.random.randn(n_samples, n_features)
    
    # 真实的因子收益（只有前5个因子有效）
    true_weights = np.zeros(n_features)
    true_weights[:5] = [0.02, -0.015, 0.01, -0.008, 0.012]
    
    # 生成收益率（加入噪声）
    noise = np.random.normal(0, 0.05, n_samples)
    y = X @ true_weights + noise
    
    # 时序分割
    split = int(n_samples * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 比较不同模型
    models = {
        'OLS': LinearRegression(),
        'Ridge(alpha=0.1)': Ridge(alpha=0.1),
        'Ridge(alpha=1.0)': Ridge(alpha=1.0),
        'LASSO(alpha=0.001)': Lasso(alpha=0.001, max_iter=10000),
        'LASSO(alpha=0.01)': Lasso(alpha=0.01, max_iter=10000),
        'ElasticNet(alpha=0.01)': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)
    }
    
    print("=" * 70)
    print("线性回归模型比较")
    print("=" * 70)
    print(f"{'模型':<25} {'训练R²':<12} {'测试R²':<12} {'测试MSE':<12}")
    print("-" * 70)
    
    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        mse_test = mean_squared_error(y_test, y_pred_test)
        
        print(f"{name:<25} {r2_train:<12.4f} {r2_test:<12.4f} {mse_test:<12.6f}")
        
        results[name] = {
            'r2_test': r2_test,
            'mse_test': mse_test,
            'coef': model.coef_
        }
    
    # LASSO特征选择结果
    print("\n" + "=" * 70)
    print("LASSO特征选择结果 (alpha=0.01)")
    print("=" * 70)
    lasso_coef = results['LASSO(alpha=0.01)']['coef']
    nonzero_idx = np.where(np.abs(lasso_coef) > 1e-6)[0]
    print(f"非零系数特征数: {len(nonzero_idx)} / {n_features}")
    for idx in nonzero_idx:
        print(f"  特征 {idx+1}: 系数 = {lasso_coef[idx]:.6f}")
    
    # 可视化系数比较
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    model_names = list(results.keys())
    for idx, (name, ax) in enumerate(zip(model_names, axes.flatten())):
        coef = results[name]['coef']
        colors = ['red' if abs(c) > 1e-6 else 'gray' for c in coef]
        ax.bar(range(n_features), coef, color=colors, alpha=0.7)
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.set_title(name)
        ax.set_xlabel('特征索引')
        ax.set_ylabel('系数值')
    
    plt.suptitle('不同线性模型的系数比较', fontsize=14)
    plt.tight_layout()
    plt.savefig('linear_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

demonstrate_linear_models()
```

### 5.3.2 练习题

**练习1：** 推导Ridge回归的偏差-方差分解，证明Ridge回归通过增加偏差来降低方差，从而可能降低总误差。

**练习2：** 编写Python代码，使用坐标下降法（Coordinate Descent）实现LASSO回归，并与sklearn的结果对比。

**练习3：** 在因子模型中，使用Elastic Net选择因子，分析不同 $\alpha$ 值对因子选择结果的影响。

**练习4：** 证明当 $\lambda \to 0$ 时，Ridge回归退化为普通最小二乘法；当 $\lambda \to \infty$ 时，Ridge回归的系数趋近于零。

**练习5：** 使用模拟的A股数据，构建一个多因子模型，使用Ridge回归预测个股收益率，并进行时序交叉验证。

### 5.3.3 练习题参考答案

**练习1参考答案：**

Ridge回归的偏差-方差分解：

设真实关系为 $y = \mathbf{x}^T \mathbf{w}^* + \epsilon$，Ridge估计量为 $\hat{\mathbf{w}}_{Ridge} = (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$。

对于新样本 $\mathbf{x}_0$，预测为 $\hat{y}_0 = \mathbf{x}_0^T \hat{\mathbf{w}}_{Ridge}$。

预测的期望平方误差可以分解为：

$$
\mathbb{E}[(y_0 - \hat{y}_0)^2] = \text{Bias}^2 + \text{Variance} + \sigma^2
$$

其中：

$$
\text{Bias}^2 = \left(\mathbf{x}_0^T \mathbf{w}^* - \mathbb{E}[\mathbf{x}_0^T \hat{\mathbf{w}}_{Ridge}]\right)^2
$$

$$
\text{Variance} = \text{Var}(\mathbf{x}_0^T \hat{\mathbf{w}}_{Ridge}) = \sigma^2 \mathbf{x}_0^T (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1} \mathbf{X}^T\mathbf{X} (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1} \mathbf{x}_0
$$

当 $\lambda > 0$ 时：
- $(\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}$ 的对角元素小于 $(\mathbf{X}^T\mathbf{X})^{-1}$ 的对角元素（因为增加了正定矩阵），所以Variance减小
- 但 $\mathbb{E}[\hat{\mathbf{w}}_{Ridge}] \neq \mathbf{w}^*$（有偏估计），所以Bias增加

当 $\lambda$ 选择适当时，Bias的增加小于Variance的减少，总误差降低。

```python
import numpy as np
import matplotlib.pyplot as plt

def bias_variance_demo():
    """演示Ridge回归的偏差-方差权衡"""
    np.random.seed(42)
    n_samples = 100
    n_features = 50
    
    # 真实参数（稀疏）
    w_true = np.zeros(n_features)
    w_true[:5] = [1, -0.5, 0.8, -0.3, 0.6]
    
    X = np.random.randn(n_samples, n_features)
    y = X @ w_true + np.random.normal(0, 1, n_samples)
    
    # 不同lambda下的偏差和方差
    lambdas = np.logspace(-4, 2, 50)
    biases = []
    variances = []
    total_errors = []
    
    for lam in lambdas:
        # 多次实验估计偏差和方差
        predictions = []
        for _ in range(200):
            X_sample = X[np.random.choice(n_samples, n_samples, replace=True)]
            y_sample = X_sample @ w_true + np.random.normal(0, 1, n_samples)
            
            # Ridge估计
            XtX = X_sample.T @ X_sample
            w_ridge = np.linalg.solve(XtX + lam * np.eye(n_features), X_sample.T @ y_sample)
            pred = X[0] @ w_ridge
            predictions.append(pred)
        
        predictions = np.array(predictions)
        bias = (np.mean(predictions) - X[0] @ w_true) ** 2
        variance = np.var(predictions)
        
        biases.append(bias)
        variances.append(variance)
        total_errors.append(bias + variance + 1)  # +1是噪声方差
    
    plt.figure(figsize=(10, 6))
    plt.plot(np.log10(lambdas), biases, 'b-', label='Bias²')
    plt.plot(np.log10(lambdas), variances, 'r-', label='Variance')
    plt.plot(np.log10(lambdas), total_errors, 'k-', linewidth=2, label='Total Error')
    plt.xlabel('log10(lambda)')
    plt.ylabel('Error')
    plt.title('Ridge回归的偏差-方差权衡')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

bias_variance_demo()
```

**练习2参考答案：**

```python
import numpy as np
from sklearn.linear_model import Lasso

class LassoCoordinateDescent:
    """
    坐标下降法实现LASSO回归
    
    目标函数: min (1/2n) ||y - Xw||^2 + lambda * ||w||_1
    
    对每个坐标w_j，固定其他坐标，优化w_j:
    w_j = S(X_j^T r_j + n*w_j, lambda) / (X_j^T X_j)
    
    其中 S(z, lambda) = sign(z) * max(|z| - lambda, 0) 是软阈值函数
    r_j = y - X_{-j} w_{-j} 是当前残差
    """
    
    def __init__(self, alpha=0.01, max_iter=1000, tol=1e-6):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.coef_ = None
        self.intercept_ = None
    
    @staticmethod
    def soft_threshold(rho, lam):
        """软阈值函数"""
        return np.sign(rho) * max(abs(rho) - lam, 0)
    
    def fit(self, X, y):
        n, p = X.shape
        self.coef_ = np.zeros(p)
        self.intercept_ = np.mean(y)
        residual = y - self.intercept_ - X @ self.coef_
        
        for iteration in range(self.max_iter):
            coef_old = self.coef_.copy()
            
            for j in range(p):
                # 添加第j个特征的贡献到残差
                residual += X[:, j] * self.coef_[j]
                
                # 计算第j个坐标的最优值
                rho = X[:, j] @ residual / n
                z = X[:, j] @ X[:, j] / n
                
                self.coef_[j] = self.soft_threshold(rho, self.alpha) / z
                
                # 从残差中减去第j个特征的贡献
                residual -= X[:, j] * self.coef_[j]
            
            # 检查收敛
            if np.max(np.abs(self.coef_ - coef_old)) < self.tol:
                break
        
        return self
    
    def predict(self, X):
        return self.intercept_ + X @ self.coef_

# 对比测试
np.random.seed(42)
n, p = 200, 20
X = np.random.randn(n, p)
w_true = np.zeros(p)
w_true[:5] = [2, -1.5, 1, -0.8, 1.2]
y = X @ w_true + np.random.normal(0, 1, n)

# 自实现
my_lasso = LassoCoordinateDescent(alpha=0.01, max_iter=10000)
my_lasso.fit(X, y)

# sklearn
sk_lasso = Lasso(alpha=0.01, max_iter=10000)
sk_lasso.fit(X, y)

print("自实现LASSO系数:", my_lasso.coef_.round(4))
print("sklearn LASSO系数:", sk_lasso.coef_.round(4))
print("系数差异:", np.max(np.abs(my_lasso.coef_ - sk_lasso.coef_)).round(6))
```

**练习3参考答案：**

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n_samples = 500
n_features = 15

X = np.random.randn(n_samples, n_features)
# 真实有效因子
true_coef = np.zeros(n_features)
true_coef[[0, 2, 5, 8, 12]] = [0.03, -0.02, 0.015, -0.01, 0.025]
y = X @ true_coef + np.random.normal(0, 0.04, n_samples)

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 不同alpha值的Elastic Net
alphas = [0.001, 0.01, 0.1, 0.5, 1.0]
l1_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]

print("Elastic Net因子选择结果:")
print("=" * 80)

for alpha in alphas:
    for l1_ratio in l1_ratios:
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)
        model.fit(X_scaled, y)
        n_selected = np.sum(np.abs(model.coef_) > 1e-6)
        r2 = model.score(X_scaled, y)
        print(f"alpha={alpha:.3f}, l1_ratio={l1_ratio:.1f}: "
              f"选中{n_selected:2d}个因子, R²={r2:.4f}")
```

**练习4参考答案：**

证明Ridge回归系数的极限行为：

$$
\hat{\mathbf{w}}_{Ridge} = (\mathbf{X}^T\mathbf{X} + N\lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}
$$

**当 $\lambda \to 0$：**

$$
\lim_{\lambda \to 0} \hat{\mathbf{w}}_{Ridge} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y} = \hat{\mathbf{w}}_{OLS}
$$

这就是普通最小二乘法的解。

**当 $\lambda \to \infty$：**

$$
\lim_{\lambda \to \infty} \hat{\mathbf{w}}_{Ridge} = \lim_{\lambda \to \infty} (N\lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y} = \lim_{\lambda \to \infty} \frac{\mathbf{X}^T\mathbf{y}}{N\lambda} = \mathbf{0}
$$

所有系数趋近于零，模型退化为常数预测（截距项）。

**练习5参考答案：**

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

def multi_factor_ridge_model():
    """多因子Ridge回归模型"""
    np.random.seed(42)
    n_days = 1500
    n_stocks = 100
    n_factors = 10
    
    # 模拟因子暴露（横截面数据）
    dates = pd.bdate_range('2019-01-01', periods=n_days)
    
    results = []
    for t in range(n_days):
        # 每天的因子暴露
        factor_exposure = np.random.randn(n_stocks, n_factors)
        
        # 因子收益（随时间变化）
        factor_returns = np.random.normal(0.001, 0.01, n_factors)
        
        # 股票收益率 = 因子收益 + 特质风险
        stock_returns = factor_exposure @ factor_returns + np.random.normal(0, 0.02, n_stocks)
        
        results.append({
            'date': dates[t],
            'returns': stock_returns,
            'factors': factor_exposure
        })
    
    # 时序交叉验证
    tscv = TimeSeriesSplit(n_splits=5)
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    
    all_predictions = []
    all_actuals = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(range(n_days))):
        X_train = np.vstack([results[i]['factors'] for i in train_idx])
        y_train = np.concatenate([results[i]['returns'] for i in train_idx])
        X_test = np.vstack([results[i]['factors'] for i in test_idx])
        y_test = np.concatenate([results[i]['returns'] for i in test_idx])
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        model = RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=3))
        model.fit(X_train_s, y_train)
        
        y_pred = model.predict(X_test_s)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        
        print(f"Fold {fold+1}: alpha={model.alpha_:.2f}, R²={r2:.4f}, MSE={mse:.6f}")
        
        all_predictions.extend(y_pred)
        all_actuals.extend(y_test)
    
    print(f"\n总体 R²: {r2_score(all_actuals, all_predictions):.4f}")

multi_factor_ridge_model()
```

---

## 5.4 分类模型

### 5.4.1 逻辑回归

逻辑回归是最基本的分类模型，虽然名字中有"回归"，但实际上是分类算法。

**1. 数学推导**

**Sigmoid函数：**

逻辑回归使用Sigmoid函数将线性组合映射到 $[0, 1]$ 区间：

$$
\sigma(z) = \frac{1}{1 + e^{-z}} = \frac{e^z}{1 + e^z}
$$

Sigmoid函数的重要性质：

$$
\sigma'(z) = \sigma(z)(1 - \sigma(z))
$$

$$
\sigma(-z) = 1 - \sigma(z)
$$

$$
\sigma(z) \text{的逆函数: } \sigma^{-1}(p) = \log\frac{p}{1-p} = \text{logit}(p)
$$

**模型定义：**

给定特征 $\mathbf{x}$，逻辑回归预测样本属于正类的概率：

$$
P(y=1 | \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}
$$

等价地，对数几率（log-odds）是特征的线性函数：

$$
\log\frac{P(y=1|\mathbf{x})}{P(y=0|\mathbf{x})} = \mathbf{w}^T \mathbf{x} + b
$$

**最大似然估计：**

假设训练样本独立同分布，对数似然函数为：

$$
\ell(\mathbf{w}) = \sum_{i=1}^{N} \left[ y_i \log \sigma(\mathbf{w}^T \mathbf{x}_i) + (1-y_i) \log(1 - \sigma(\mathbf{w}^T \mathbf{x}_i)) \right]
$$

等价地，最小化负对数似然（交叉熵损失）：

$$
\mathcal{L}(\mathbf{w}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \sigma(\mathbf{w}^T \mathbf{x}_i) + (1-y_i) \log(1 - \sigma(\mathbf{w}^T \mathbf{x}_i)) \right]
$$

展开：

$$
\mathcal{L}(\mathbf{w}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i (\mathbf{w}^T \mathbf{x}_i) - \log(1 + e^{\mathbf{w}^T \mathbf{x}_i}) \right]
$$

**梯度推导：**

对 $\mathbf{w}$ 求导：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i - \sigma(\mathbf{w}^T \mathbf{x}_i) \right] \mathbf{x}_i
$$

这个梯度形式非常优美：预测误差 $(y_i - \hat{p}_i)$ 乘以特征向量 $\mathbf{x}_i$。

**梯度下降更新：**

$$
\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{w}} = \mathbf{w}^{(t)} + \frac{\eta}{N} \sum_{i=1}^{N} \left[ y_i - \sigma(\mathbf{w}^{(t)T} \mathbf{x}_i) \right] \mathbf{x}_i
$$

**2. 在涨跌预测中的应用**

在量化交易中，逻辑回归常用于预测股票涨跌方向：

- **正类（y=1）**：股票在未来N日上涨
- **负类（y=0）**：股票在未来N日下跌或持平
- **特征**：技术指标、基本面因子等
- **输出**：上涨概率 $P(y=1|\mathbf{x})$

```python
"""
5.4.1 逻辑回归在涨跌预测中的应用
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix)
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def prepare_classification_data(prices, feature_windows=[5, 10, 20], 
                                  forward_days=5, threshold=0):
    """
    准备分类数据
    
    参数:
        prices: 价格序列
        feature_windows: 特征计算窗口
        forward_days: 前瞻天数
        threshold: 分类阈值（收益率 > threshold 为正类）
    """
    features = pd.DataFrame(index=prices.index)
    
    # 收益率特征
    for w in feature_windows:
        features[f'ret_{w}d'] = prices.pct_change(w)
    
    # 波动率特征
    for w in feature_windows:
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
    
    # 动量特征（价格相对SMA的偏离）
    for w in feature_windows:
        sma = prices.rolling(w).mean()
        features[f'momentum_{w}d'] = prices / sma - 1
    
    # RSI
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=14).mean()
    avg_loss = loss.ewm(span=14).mean()
    features['rsi'] = 100 - (100 / (1 + avg_gain / avg_loss))
    
    # 标签：未来N日收益率是否为正
    forward_return = prices.pct_change(forward_days).shift(-forward_days)
    labels = (forward_return > threshold).astype(int)
    
    return features, labels


def logistic_regression_stock_prediction():
    """逻辑回归股票涨跌预测完整示例"""
    np.random.seed(42)
    
    # 模拟价格数据
    n_days = 1500
    dates = pd.bdate_range('2019-01-01', periods=n_days)
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    
    # 准备数据
    X, y = prepare_classification_data(prices, forward_days=5)
    
    # 移除NaN
    valid_mask = ~X.isnull().any(axis=1) & ~y.isnull()
    X = X[valid_mask]
    y = y[valid_mask]
    
    print(f"数据集大小: {len(X)} 样本, {X.shape[1]} 特征")
    print(f"正类比例: {y.mean():.2%}")
    
    # 时序交叉验证
    tscv = TimeSeriesSplit(n_splits=5)
    
    results = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        # 训练逻辑回归（带L2正则化）
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        model.fit(X_train_s, y_train)
        
        # 预测
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1]
        
        # 评估
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            'fold': fold + 1,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc
        })
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)
        
        print(f"Fold {fold+1}: Acc={acc:.4f}, Prec={prec:.4f}, "
              f"Rec={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("平均结果:")
    results_df = pd.DataFrame(results)
    print(results_df.mean(numeric_only=True).round(4))
    
    # 特征系数
    print("\n特征系数（逻辑回归权重）:")
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_[0],
        'Abs_Coefficient': np.abs(model.coef_[0])
    }).sort_values('Abs_Coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    
    return results_df, coef_df

results_df, coef_df = logistic_regression_stock_prediction()
```

### 5.4.2 支持向量机（SVM）

**1. 数学原理**

**线性可分情况（硬间隔）：**

给定训练数据 $\{(\mathbf{x}_i, y_i)\}$，其中 $y_i \in \{-1, +1\}$，SVM寻找一个超平面 $\mathbf{w}^T \mathbf{x} + b = 0$，使得两类之间的间隔（margin）最大化。

**间隔的定义：**

点到超平面的距离：

$$
d = \frac{|\mathbf{w}^T \mathbf{x} + b|}{\|\mathbf{w}\|}
$$

分类约束：

$$
y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1, \quad \forall i
$$

间隔宽度为 $\frac{2}{\|\mathbf{w}\|}$。

**优化问题：**

$$
\max_{\mathbf{w}, b} \frac{2}{\|\mathbf{w}\|} \quad \text{subject to } y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1
$$

等价地：

$$
\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 \quad \text{subject to } y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1
$$

**对偶问题（Lagrange对偶）：**

引入拉格朗日乘子 $\alpha_i \geq 0$：

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \frac{1}{2}\|\mathbf{w}\|^2 - \sum_{i=1}^{N} \alpha_i [y_i(\mathbf{w}^T\mathbf{x}_i + b) - 1]
$$

对偶问题：

$$
\max_{\boldsymbol{\alpha}} \sum_{i=1}^{N} \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j \mathbf{x}_i^T \mathbf{x}_j
$$

$$
\text{subject to } \sum_{i=1}^{N} \alpha_i y_i = 0, \quad \alpha_i \geq 0
$$

这是一个二次规划问题，可以用SMO（Sequential Minimal Optimization）等算法高效求解。

**软间隔（Soft Margin）：**

当数据线性不可分时，引入松弛变量 $\xi_i \geq 0$：

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \xi_i
$$

$$
\text{subject to } y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0
$$

其中 $C > 0$ 是正则化参数，控制间隔宽度和分类错误的权衡。

**核函数（Kernel Function）：**

通过核技巧，SVM可以处理非线性分类问题。核函数将数据映射到高维空间：

$$
K(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)
$$

常用核函数：

| 核函数 | 公式 | 特点 |
|--------|------|------|
| 线性核 | $K(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i^T \mathbf{x}_j$ | 最简单，适合线性可分 |
| 多项式核 | $K(\mathbf{x}_i, \mathbf{x}_j) = (\mathbf{x}_i^T \mathbf{x}_j + c)^d$ | 可控的非线性度 |
| RBF核（高斯核） | $K(\mathbf{x}_i, \mathbf{x}_j) = e^{-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2}$ | 最常用，万能近似 |
| Sigmoid核 | $K(\mathbf{x}_i, \mathbf{x}_j) = \tanh(\alpha \mathbf{x}_i^T \mathbf{x}_j + c)$ | 类似神经网络 |

**2. Python实现**

```python
"""
5.4.2 支持向量机（SVM）在金融中的应用
"""
import numpy as np
import pandas as pd
from sklearn.svm import SVC, SVR
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                              roc_auc_score)

def svm_stock_classification():
    """SVM股票涨跌分类"""
    np.random.seed(42)
    
    # 生成数据
    n_samples = 1000
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    # 非线性决策边界
    y = ((X[:, 0] + X[:, 1]**2 + np.sin(X[:, 2]) > 0.5)).astype(int)
    
    # 时序分割
    split = int(n_samples * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 标准化（SVM对特征尺度敏感）
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # 比较不同核函数
    kernels = {
        'Linear': {'kernel': 'linear', 'C': 1.0},
        'RBF (C=1)': {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale'},
        'RBF (C=10)': {'kernel': 'rbf', 'C': 10.0, 'gamma': 'scale'},
        'Poly (d=3)': {'kernel': 'poly', 'C': 1.0, 'degree': 3, 'gamma': 'scale'}
    }
    
    print("=" * 60)
    print("SVM不同核函数比较")
    print("=" * 60)
    
    for name, params in kernels.items():
        model = SVC(**params, random_state=42)
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        
        # 对于SVM，使用decision_function计算AUC
        y_score = model.decision_function(X_test_s)
        auc = roc_auc_score(y_test, y_score)
        acc = accuracy_score(y_test, y_pred)
        
        print(f"{name:<15}: Acc={acc:.4f}, AUC={auc:.4f}, "
              f"支持向量数={model.n_support_.sum()}")
    
    # 网格搜索最优参数
    print("\n" + "=" * 60)
    print("网格搜索最优SVM参数")
    print("=" * 60)
    
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.01, 0.1],
        'kernel': ['rbf']
    }
    
    tscv = TimeSeriesSplit(n_splits=3)
    grid_search = GridSearchCV(SVC(random_state=42), param_grid, 
                               cv=tscv, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train_s, y_train)
    
    print(f"最优参数: {grid_search.best_params_}")
    print(f"最优AUC: {grid_search.best_score_:.4f}")
    
    # 在测试集上评估
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_s)
    print(f"\n测试集分类报告:")
    print(classification_report(y_test, y_pred))

svm_stock_classification()
```

### 5.4.3 决策树

**1. 信息增益与基尼系数**

决策树通过递归地选择最优特征和分裂点来构建树形结构。

**信息增益（Information Gain）**

基于信息熵（Entropy）：

$$
H(S) = -\sum_{c=1}^{C} p_c \log_2 p_c
$$

其中 $p_c$ 是类别 $c$ 在集合 $S$ 中的比例。

信息增益是分裂前后熵的减少量：

$$
IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)
$$

**基尼系数（Gini Index）**

$$
Gini(S) = 1 - \sum_{c=1}^{C} p_c^2
$$

基尼系数衡量从集合中随机抽取两个样本，它们类别不同的概率。

基尼增益：

$$
\Delta Gini = Gini(S) - \sum_{v} \frac{|S_v|}{|S|} Gini(S_v)
$$

**比较：**
- 信息熵：计算稍慢，但理论上更严谨
- 基尼系数：计算更快，通常效果相近
- sklearn默认使用基尼系数

**2. 剪枝策略**

决策树容易过拟合，需要通过剪枝来控制模型复杂度。

**预剪枝（Pre-pruning）：**

在构建过程中限制树的生长：
- 限制最大深度（`max_depth`）
- 限制叶子节点的最小样本数（`min_samples_leaf`）
- 限制分裂所需的最小样本数（`min_samples_split`）
- 限制最小信息增益（`min_impurity_decrease`）

**后剪枝（Post-pruning）：**

先构建完整的树，然后从底部开始剪掉不重要的子树。sklearn中使用`ccp_alpha`（Cost Complexity Pruning）参数：

$$
R_\alpha(T) = R(T) + \alpha |T|
$$

其中 $R(T)$ 是树的误分类率，$|T|$ 是叶子节点数，$\alpha$ 控制剪枝强度。

```python
"""
5.4.3 决策树在金融中的应用
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def decision_tree_analysis():
    """决策树分析：过拟合与剪枝"""
    np.random.seed(42)
    
    # 生成数据
    n_samples = 800
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    # 简单决策规则
    y = ((X[:, 0] > 0) & (X[:, 1] < 0.5)).astype(int)
    
    # 分割数据
    split = int(n_samples * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # 不同深度的决策树
    depths = [1, 2, 3, 5, 10, 20, None]
    
    print("=" * 60)
    print("决策树深度 vs 过拟合")
    print("=" * 60)
    print(f"{'深度':<10} {'训练准确率':<15} {'测试准确率':<15} {'测试AUC':<10}")
    print("-" * 60)
    
    train_accs = []
    test_accs = []
    test_aucs = []
    
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(X_train, y_train)
        
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        test_aucs.append(test_auc)
        
        depth_str = str(depth) if depth is not None else 'None(无限)'
        print(f"{depth_str:<10} {train_acc:<15.4f} {test_acc:<15.4f} {test_auc:<10.4f}")
    
    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    depth_labels = [str(d) if d is not None else 'None' for d in depths]
    
    axes[0].plot(depth_labels, train_accs, 'b-o', label='训练准确率')
    axes[0].plot(depth_labels, test_accs, 'r-o', label='测试准确率')
    axes[0].set_xlabel('树深度')
    axes[0].set_ylabel('准确率')
    axes[0].set_title('决策树深度 vs 准确率')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(depth_labels, test_aucs, 'g-o')
    axes[1].set_xlabel('树深度')
    axes[1].set_ylabel('AUC')
    axes[1].set_title('决策树深度 vs AUC')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('decision_tree_depth.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 特征重要性
    best_depth = 3
    model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
    model.fit(X_train, y_train)
    
    print(f"\n深度={best_depth}的决策树特征重要性:")
    for i, imp in enumerate(model.feature_importances_):
        if imp > 0:
            print(f"  特征 {i+1}: {imp:.4f}")

decision_tree_analysis()
```

### 5.4.4 练习题

**练习1：** 推导逻辑回归的梯度，并证明Sigmoid函数的导数满足 $\sigma'(z) = \sigma(z)(1-\sigma(z))$。

**练习2：** 比较逻辑回归和SVM在金融涨跌预测任务中的表现，分析各自的优势和劣势。

**练习3：** 编写Python代码，实现CART（Classification and Regression Trees）算法的核心分裂逻辑，使用基尼系数作为分裂准则。

**练习4：** 解释为什么SVM在金融数据中可能不如树模型表现好？从数据特性的角度分析。

**练习5：** 使用真实或模拟的股票数据，构建一个逻辑回归模型预测涨跌，并进行完整的时序交叉验证和绩效分析。

### 5.4.5 练习题参考答案

**练习1参考答案：**

**Sigmoid函数导数推导：**

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

令 $u = 1 + e^{-z}$，则 $\sigma(z) = u^{-1}$。

$$
\sigma'(z) = -u^{-2} \cdot \frac{du}{dz} = -u^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1+e^{-z})^2}
$$

注意到 $e^{-z} = (1+e^{-z}) - 1$，所以：

$$
\sigma'(z) = \frac{(1+e^{-z}) - 1}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}} - \frac{1}{(1+e^{-z})^2} = \sigma(z) - \sigma(z)^2 = \sigma(z)(1-\sigma(z))
$$

**逻辑回归梯度推导：**

$$
\mathcal{L}(\mathbf{w}) = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))\right]
$$

其中 $z_i = \mathbf{w}^T\mathbf{x}_i$。

对 $w_j$ 求偏导：

$$
\frac{\partial \mathcal{L}}{\partial w_j} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\frac{\sigma'(z_i)}{\sigma(z_i)} - (1-y_i)\frac{\sigma'(z_i)}{1-\sigma(z_i)}\right] x_{ij}
$$

利用 $\sigma'(z) = \sigma(z)(1-\sigma(z))$：

$$
= -\frac{1}{N}\sum_{i=1}^{N}\left[y_i(1-\sigma(z_i)) - (1-y_i)\sigma(z_i)\right] x_{ij}
$$

$$
= -\frac{1}{N}\sum_{i=1}^{N}\left[y_i - y_i\sigma(z_i) - \sigma(z_i) + y_i\sigma(z_i)\right] x_{ij}
$$

$$
= -\frac{1}{N}\sum_{i=1}^{N}\left[y_i - \sigma(z_i)\right] x_{ij}
$$

写成向量形式：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i - \sigma(\mathbf{w}^T\mathbf{x}_i)\right]\mathbf{x}_i = -\frac{1}{N}\mathbf{X}^T(\mathbf{y} - \boldsymbol{\sigma})
$$

**练习2参考答案：**

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

def compare_classifiers():
    """比较不同分类器在涨跌预测中的表现"""
    np.random.seed(42)
    
    n_samples = 1500
    n_features = 15
    X = np.random.randn(n_samples, n_features)
    # 混合线性和非线性模式
    y = ((0.3*X[:,0] - 0.2*X[:,1] + 0.1*X[:,2]**2 + 
          np.sin(X[:,3]) + np.random.normal(0, 0.5, n_samples)) > 0).astype(int)
    
    split = int(n_samples * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(C=1.0, max_iter=1000),
        'SVM (Linear)': SVC(kernel='linear', C=1.0, probability=True),
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, probability=True),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5)
    }
    
    print(f"{'模型':<25} {'准确率':<10} {'AUC':<10}")
    print("-" * 45)
    
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        print(f"{name:<25} {acc:<10.4f} {auc:<10.4f}")

compare_classifiers()
```

**分析**：
- **逻辑回归**：适合线性可分或近似线性可分的数据，计算快，可解释性强。但在金融数据中，关系往往是非线性的。
- **SVM**：通过核函数可以处理非线性，但对参数敏感，训练速度较慢，不适合大规模数据。金融数据的噪声可能影响SVM的超平面定位。
- **树模型**：天然处理非线性关系，对异常值鲁棒，不需要特征标准化。在金融数据中通常表现更好。

**练习3参考答案：**

```python
import numpy as np

def gini_index(y):
    """计算基尼系数"""
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1 - np.sum(probs ** 2)

def find_best_split(X, y, feature_idx):
    """
    找到特征feature_idx的最佳分裂点
    
    返回: (best_threshold, best_gain, left_indices, right_indices)
    """
    values = np.unique(X[:, feature_idx])
    
    if len(values) <= 1:
        return None, -1, None, None
    
    parent_gini = gini_index(y)
    best_gain = -1
    best_threshold = None
    
    for i in range(len(values) - 1):
        threshold = (values[i] + values[i+1]) / 2
        
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            continue
        
        n_left = left_mask.sum()
        n_right = right_mask.sum()
        n_total = len(y)
        
        weighted_gini = (n_left / n_total) * gini_index(y[left_mask]) + \
                        (n_right / n_total) * gini_index(y[right_mask])
        
        gain = parent_gini - weighted_gini
        
        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold
    
    return best_threshold, best_gain, None, None

# 测试
np.random.seed(42)
X_test = np.array([[1, 2], [2, 3], [3, 1], [4, 5], [5, 4], [6, 6]])
y_test = np.array([0, 0, 0, 1, 1, 1])

print(f"父节点基尼系数: {gini_index(y_test):.4f}")
for f in range(X_test.shape[1]):
    threshold, gain, _, _ = find_best_split(X_test, y_test, f)
    print(f"特征{f}最佳分裂点: {threshold}, 信息增益: {gain:.4f}")
```

**练习4参考答案：**

SVM在金融数据中可能不如树模型的原因：

1. **噪声敏感性**：SVM对噪声点敏感，因为支持向量决定了决策边界。金融数据噪声大（低信噪比），噪声点可能被选为支持向量，导致决策边界偏移。

2. **非线性交互**：金融因子之间的交互关系复杂，SVM的核函数选择和参数调优困难。树模型天然处理特征交互。

3. **特征尺度**：SVM对特征尺度敏感，需要仔细标准化。树模型对特征尺度不敏感。

4. **缺失值处理**：SVM不能直接处理缺失值，需要预处理。树模型（如XGBoost）可以原生处理缺失值。

5. **可解释性**：SVM的决策边界难以解释。树模型可以输出特征重要性，更适合因子分析。

6. **类别不平衡**：金融数据中涨跌比例可能不平衡，SVM需要额外的类别权重调整。

**练习5参考答案：**

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)

def complete_logistic_regression_pipeline():
    """完整的逻辑回归涨跌预测管道"""
    np.random.seed(42)
    
    # 模拟数据
    n_days = 2000
    dates = pd.bdate_range('2018-01-01', periods=n_days)
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    
    # 构建特征
    features = pd.DataFrame(index=prices.index)
    for w in [5, 10, 20, 60]:
        features[f'ret_{w}d'] = prices.pct_change(w)
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
        features[f'mom_{w}d'] = prices / prices.rolling(w).mean() - 1
    
    # RSI
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    features['rsi'] = 100 - (100 / (1 + gain.ewm(14).mean() / loss.ewm(14).mean()))
    
    # 标签
    labels = (prices.pct_change(5).shift(-5) > 0).astype(int)
    
    # 清洗
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X = features[valid].values
    y = labels[valid].values
    
    # 时序交叉验证
    tscv = TimeSeriesSplit(n_splits=5)
    
    fold_results = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        # 不同C值
        for C in [0.01, 0.1, 1.0, 10.0]:
            model = LogisticRegression(C=C, max_iter=1000, random_state=42)
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
            y_prob = model.predict_proba(X_te_s)[:, 1]
            
            fold_results.append({
                'fold': fold + 1,
                'C': C,
                'accuracy': accuracy_score(y_te, y_pred),
                'precision': precision_score(y_te, y_pred, zero_division=0),
                'recall': recall_score(y_te, y_pred, zero_division=0),
                'f1': f1_score(y_te, y_pred, zero_division=0),
                'auc': roc_auc_score(y_te, y_prob)
            })
    
    results_df = pd.DataFrame(fold_results)
    
    # 按C值分组求平均
    print("不同C值的平均表现:")
    print(results_df.groupby('C')[['accuracy', 'precision', 'recall', 'f1', 'auc']]
          .mean().round(4))

complete_logistic_regression_pipeline()
```

---

## 5.5 集成方法

### 5.5.1 Bagging

**1. Bootstrap Aggregating原理**

Bagging（Bootstrap Aggregating）由Leo Breiman于1996年提出，核心思想是通过**并行**训练多个基模型，然后聚合它们的预测结果来降低方差。

**算法步骤：**

1. 从训练集中有放回地抽样 $B$ 个Bootstrap样本，每个样本大小为 $N$
2. 在每个Bootstrap样本上独立训练一个基模型 $h_b(\mathbf{x})$
3. 聚合预测结果：
   - **回归**：$\hat{y} = \frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})$
   - **分类**：多数投票或概率平均

**方差降低的数学解释：**

假设 $B$ 个基模型的预测误差为 $\epsilon_1, \epsilon_2, \ldots, \epsilon_B$，每个基模型的方差为 $\sigma^2$，基模型之间的相关系数为 $\rho$。

Bagging后的方差为：

$$
\text{Var}_{Bagging} = \rho \sigma^2 + \frac{1-\rho}{B} \sigma^2
$$

当 $B \to \infty$ 时：

$$
\text{Var}_{Bagging} \to \rho \sigma^2
$$

因此，Bagging通过降低 $\frac{1-\rho}{B}\sigma^2$ 这一项来减少方差。基模型之间的相关性 $\rho$ 越低，方差降低越明显。

**2. 随机森林**

随机森林（Random Forest）是Bagging最重要的实现，由Breiman于2001年提出。它在Bagging的基础上引入了**特征随机选择**，进一步降低基模型之间的相关性。

**算法：**

1. 从训练集中有放回地抽样 $B$ 个Bootstrap样本
2. 在每个Bootstrap样本上训练一棵决策树，但在每个节点分裂时：
   - 随机选择 $m$ 个特征（$m < p$）
   - 从这 $m$ 个特征中选择最优分裂点
3. 聚合所有树的预测

**特征随机选择的影响：**

- 降低了树之间的相关性 $\rho$
- 增加了每棵树的偏差（因为可能错过最优特征）
- 但总体上降低了Bagging的方差

通常 $m = \lfloor \sqrt{p} \rfloor$（分类）或 $m = \lfloor p/3 \rfloor$（回归）。

**3. 特征重要性**

随机森林提供两种特征重要性度量：

**不纯度重要性（Mean Decrease Impurity）：**

$$
\text{Importance}(j) = \frac{1}{B} \sum_{b=1}^{B} \sum_{t \in T_b: v(t)=j} \frac{n_t}{N} \Delta i(t)
$$

其中 $\Delta i(t)$ 是节点 $t$ 分裂带来的不纯度减少量。

**排列重要性（Permutation Importance）：**

随机打乱特征 $j$ 的值，观察模型性能的下降程度：

$$
\text{PermImportance}(j) = \text{Performance}_{original} - \text{Performance}_{permuted_j}
$$

排列重要性更可靠，因为它直接衡量特征对预测的贡献。

**4. Python实现股票涨跌预测**

```python
"""
5.5.1 随机森林股票涨跌预测
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report)
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def random_forest_stock_prediction():
    """随机森林股票涨跌预测"""
    np.random.seed(42)
    
    # 生成模拟数据
    n_days = 1500
    dates = pd.bdate_range('2019-01-01', periods=n_days)
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    
    # 构建特征
    features = pd.DataFrame(index=prices.index)
    for w in [5, 10, 20, 60]:
        features[f'ret_{w}d'] = prices.pct_change(w)
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
        features[f'mom_{w}d'] = prices / prices.rolling(w).mean() - 1
    
    # RSI
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    features['rsi'] = 100 - (100 / (1 + gain.ewm(14).mean() / loss.ewm(14).mean()))
    
    # MACD
    ema12 = prices.ewm(span=12).mean()
    ema26 = prices.ewm(span=26).mean()
    features['macd'] = ema12 - ema26
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    
    # 布林带
    bb_mid = prices.rolling(20).mean()
    bb_std = prices.rolling(20).std()
    features['bb_pctb'] = (prices - bb_mid + 2*bb_std) / (4*bb_std)
    
    # 标签
    labels = (prices.pct_change(5).shift(-5) > 0).astype(int)
    
    # 清洗
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X = features[valid]
    y = labels[valid]
    
    print(f"数据集: {len(X)} 样本, {X.shape[1]} 特征")
    
    # 时序分割
    split = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # 网格搜索
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10, None],
        'min_samples_leaf': [5, 10, 20]
    }
    
    tscv = TimeSeriesSplit(n_splits=3)
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    grid_search = GridSearchCV(rf, param_grid, cv=tscv, 
                               scoring='roc_auc', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)
    
    print(f"\n最优参数: {grid_search.best_params_}")
    print(f"最优CV AUC: {grid_search.best_score_:.4f}")
    
    # 使用最优模型预测
    best_rf = grid_search.best_estimator_
    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:, 1]
    
    print(f"\n测试集结果:")
    print(f"  准确率: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  精确率: {precision_score(y_test, y_pred):.4f}")
    print(f"  召回率: {recall_score(y_test, y_pred):.4f}")
    print(f"  F1:     {f1_score(y_test, y_pred):.4f}")
    print(f"  AUC:    {roc_auc_score(y_test, y_prob):.4f}")
    
    # 特征重要性
    print("\n特征重要性 (Top 10):")
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Impurity': best_rf.feature_importances_
    }).sort_values('Impurity', ascending=False)
    print(importance.head(10).to_string(index=False))
    
    # 排列重要性
    perm_imp = permutation_importance(best_rf, X_test, y_test, 
                                        n_repeats=10, random_state=42, n_jobs=-1)
    perm_importance = pd.DataFrame({
        'Feature': X.columns,
        'Permutation': perm_imp.importances_mean
    }).sort_values('Permutation', ascending=False)
    
    print("\n排列重要性 (Top 10):")
    print(perm_importance.head(10).to_string(index=False))
    
    return best_rf, importance, perm_importance

best_rf, impurity_imp, perm_imp = random_forest_stock_prediction()
```

### 5.5.2 Boosting

**1. AdaBoost原理**

AdaBoost（Adaptive Boosting）由Freund和Schapire于1997年提出，通过**序列化**训练多个弱分类器，每个新分类器关注之前分类器分错的样本。

**算法：**

给定训练集 $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$，$y_i \in \{-1, +1\}$：

1. 初始化样本权重：$w_i^{(1)} = \frac{1}{N}$

2. 对于 $m = 1, 2, \ldots, M$：
   - 使用权重 $w_i^{(m)}$ 训练弱分类器 $h_m(\mathbf{x})$
   - 计算加权错误率：
   $$
   \epsilon_m = \frac{\sum_{i=1}^{N} w_i^{(m)} \mathbb{I}(h_m(\mathbf{x}_i) \neq y_i)}{\sum_{i=1}^{N} w_i^{(m)}}
   $$
   - 计算分类器权重：
   $$
   \alpha_m = \frac{1}{2} \ln\left(\frac{1 - \epsilon_m}{\epsilon_m}\right)
   $$
   - 更新样本权重：
   $$
   w_i^{(m+1)} = w_i^{(m)} \exp(-\alpha_m y_i h_m(\mathbf{x}_i))
   $$
   - 归一化权重

3. 最终分类器：
$$
H(\mathbf{x}) = \text{sign}\left(\sum_{m=1}^{M} \alpha_m h_m(\mathbf{x})\right)
$$

**直觉理解**：分类错误率低的弱分类器获得更大的权重 $\alpha_m$；被误分类的样本在下轮获得更大的权重，迫使后续分类器更关注这些"困难"样本。

**2. 梯度提升（GBDT）**

梯度提升决策树（Gradient Boosting Decision Tree）将Boosting推广到任意可微损失函数。

**核心思想：**

每一轮新树拟合的是之前模型预测的**负梯度**（即残差的近似）。

**算法：**

1. 初始化：$\hat{y}_i^{(0)} = \arg\min_c \sum_{i=1}^{N} \mathcal{L}(y_i, c)$

2. 对于 $m = 1, 2, \ldots, M$：
   - 计算伪残差（负梯度）：
   $$
   r_{im} = -\left[\frac{\partial \mathcal{L}(y_i, \hat{y}_i)}{\partial \hat{y}_i}\right]_{\hat{y}_i = \hat{y}_i^{(m-1)}}
   $$
   - 用伪残差训练决策树 $h_m(\mathbf{x})$
   - 更新预测：
   $$
   \hat{y}_i^{(m)} = \hat{y}_i^{(m-1)} + \eta \cdot h_m(\mathbf{x}_i)
   $$
   其中 $\eta$ 是学习率（shrinkage）

3. 最终模型：$\hat{y}_i = \hat{y}_i^{(M)}$

**不同损失函数的伪残差：**

| 损失函数 | 公式 | 伪残差 |
|---------|------|--------|
| MSE | $\frac{1}{2}(y - \hat{y})^2$ | $y - \hat{y}$（真实残差） |
| MAE | $|y - \hat{y}|$ | $\text{sign}(y - \hat{y})$ |
| Huber | 结合MSE和MAE | 类似MAE的梯度 |
| Log Loss | $-y\log p - (1-y)\log(1-p)$ | $y - \sigma(\hat{y})$ |

**3. XGBoost**

XGBoost（eXtreme Gradient Boosting）由陈天奇于2016年提出，是GBDT的高效实现，在Kaggle竞赛中广泛使用。

**数学推导：**

**目标函数（正则化目标）：**

$$
\mathcal{L}^{(t)} = \sum_{i=1}^{N} \mathcal{L}(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)) + \Omega(f_t)
$$

其中正则化项：

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2
$$

$T$ 是叶子节点数，$w_j$ 是第 $j$ 个叶子节点的输出值，$\gamma$ 控制树的复杂度，$\lambda$ 控制叶子权重的L2正则化。

**二阶泰勒展开：**

对损失函数在 $\hat{y}_i^{(t-1)}$ 处做二阶泰勒展开：

$$
\mathcal{L}^{(t)} \approx \sum_{i=1}^{N} \left[ \mathcal{L}(y_i, \hat{y}_i^{(t-1)}) + g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \Omega(f_t)
$$

其中：
- $g_i = \frac{\partial \mathcal{L}(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}}$ 是一阶导（梯度）
- $h_i = \frac{\partial^2 \mathcal{L}(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2}$ 是二阶导（Hessian）

去掉常数项，定义第 $t$ 棵树的最优目标：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \Omega(f_t)
$$

**定义叶子节点集合：**

将样本按叶子节点分组，设 $q(\mathbf{x})$ 表示样本 $\mathbf{x}$ 所属的叶子节点索引，$w_q$ 是该叶子节点的输出值。则：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[ \left(\sum_{i \in I_j} g_i\right) w_j + \frac{1}{2} \left(\sum_{i \in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T
$$

其中 $I_j = \{i : q(\mathbf{x}_i) = j\}$ 是属于叶子 $j$ 的样本集合。

**最优叶子权重：**

对 $w_j$ 求导并令其为零：

$$
w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}
$$

**最优目标值（结构分数）：**

$$
\tilde{\mathcal{L}}^{(t)*} = -\frac{1}{2} \sum_{j=1}^{T} \frac{\left(\sum_{i \in I_j} g_i\right)^2}{\sum_{i \in I_j} h_i + \lambda} + \gamma T
$$

**分裂增益：**

对于叶子节点分裂为左右两个子节点，分裂的增益为：

$$
\text{Gain} = \frac{1}{2} \left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

其中 $G_L = \sum_{i \in I_L} g_i$，$H_L = \sum_{i \in I_L} h_i$，以此类推。

只有当 $\text{Gain} > 0$ 时才进行分裂。

**XGBoost vs GBDT的关键改进：**

| 特性 | GBDT | XGBoost |
|------|------|---------|
| 损失函数优化 | 一阶梯度 | 二阶梯度（牛顿法） |
| 正则化 | 无 | L1+L2正则化 |
| 缺失值处理 | 需预处理 | 原生支持 |
| 列抽样 | 无 | 支持（类似随机森林） |
| 并行化 | 不支持 | 特征级别并行 |

**Python实现：**

```python
"""
5.5.2 XGBoost股票涨跌预测
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
import matplotlib.pyplot as plt

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost未安装，请运行: pip install xgboost")

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def xgboost_stock_prediction():
    """XGBoost股票涨跌预测"""
    if not HAS_XGB:
        return
    
    np.random.seed(42)
    
    # 生成数据
    n_days = 2000
    dates = pd.bdate_range('2018-01-01', periods=n_days)
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    
    # 特征工程
    features = pd.DataFrame(index=prices.index)
    for w in [5, 10, 20, 60]:
        features[f'ret_{w}d'] = prices.pct_change(w)
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
        features[f'mom_{w}d'] = prices / prices.rolling(w).mean() - 1
    
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    features['rsi'] = 100 - (100 / (1 + gain.ewm(14).mean() / loss.ewm(14).mean()))
    
    ema12 = prices.ewm(span=12).mean()
    ema26 = prices.ewm(span=26).mean()
    features['macd'] = ema12 - ema26
    
    labels = (prices.pct_change(5).shift(-5) > 0).astype(int)
    
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X = features[valid]
    y = labels[valid]
    
    # 时序分割
    split = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # 转换为DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    
    # 参数
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 4,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'min_child_weight': 5,
        'seed': 42
    }
    
    # 训练（使用early stopping）
    evals_result = {}
    model = xgb.train(
        params, dtrain,
        num_boost_round=500,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=False
    )
    
    print(f"最优轮数: {model.best_iteration}")
    
    # 预测
    y_prob = model.predict(dtest)
    y_pred = (y_prob > 0.5).astype(int)
    
    print(f"\n测试集结果:")
    print(f"  准确率: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  AUC:    {roc_auc_score(y_test, y_prob):.4f}")
    
    # 特征重要性
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.get_score(importance_type='gain')
    }).sort_values('Importance', ascending=False)
    
    print("\n特征重要性 (Gain):")
    print(importance.head(10).to_string(index=False))
    
    # 学习曲线
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(evals_result['train']['auc'], label='训练AUC')
    ax.plot(evals_result['test']['auc'], label='验证AUC')
    ax.axvline(x=model.best_iteration, color='gray', linestyle='--', label='Early Stop')
    ax.set_xlabel('Boosting轮数')
    ax.set_ylabel('AUC')
    ax.set_title('XGBoost学习曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('xgboost_learning_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return model

if HAS_XGB:
    xgb_model = xgboost_stock_prediction()
```

**4. LightGBM**

LightGBM由微软于2017年提出，是XGBoost的高效替代方案。

**特点与优势：**

| 特性 | 描述 |
|------|------|
| **直方图算法** | 将连续特征值离散化为直方图bins，加速分裂点搜索 |
| **Leaf-wise生长** | 每次分裂选择增益最大的叶子节点（而非Level-wise），减少计算量 |
| **GOSS（Gradient-based One-Side Sampling）** | 保留大梯度样本，随机采样小梯度样本，加速训练 |
| **EFM（Exclusive Feature Bundling）** | 将互斥特征绑定，减少特征维度 |
| **类别特征支持** | 原生支持类别特征，无需one-hot编码 |

**Leaf-wise vs Level-wise：**

- **Level-wise（XGBoost）**：逐层生长，每层的所有节点都尝试分裂。优点：不容易过拟合。缺点：很多不必要的分裂。
- **Leaf-wise（LightGBM）**：每次选择增益最大的叶子节点分裂。优点：更快的收敛，更低的训练误差。缺点：可能过拟合（可通过`max_depth`和`num_leaves`控制）。

**Python实现：**

```python
"""
5.5.2 LightGBM股票涨跌预测
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("LightGBM未安装，请运行: pip install lightgbm")

def lightgbm_stock_prediction():
    """LightGBM股票涨跌预测"""
    if not HAS_LGB:
        return
    
    np.random.seed(42)
    
    # 生成数据（与XGBoost示例相同）
    n_days = 2000
    dates = pd.bdate_range('2018-01-01', periods=n_days)
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    
    features = pd.DataFrame(index=prices.index)
    for w in [5, 10, 20, 60]:
        features[f'ret_{w}d'] = prices.pct_change(w)
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
        features[f'mom_{w}d'] = prices / prices.rolling(w).mean() - 1
    
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    features['rsi'] = 100 - (100 / (1 + gain.ewm(14).mean() / loss.ewm(14).mean()))
    
    labels = (prices.pct_change(5).shift(-5) > 0).astype(int)
    
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X = features[valid]
    y = labels[valid]
    
    # 时序分割
    split = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # 创建LightGBM数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # 参数
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'verbose': -1,
        'seed': 42
    }
    
    # 训练
    callbacks = [lgb.early_stopping(stopping_rounds=50)]
    model = lgb.train(
        params, train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=callbacks
    )
    
    print(f"最优轮数: {model.best_iteration}")
    
    # 预测
    y_prob = model.predict(X_test)
    y_pred = (y_prob > 0.5).astype(int)
    
    print(f"\n测试集结果:")
    print(f"  准确率: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  AUC:    {roc_auc_score(y_test, y_prob):.4f}")
    
    # 特征重要性
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Split': model.feature_importance('split'),
        'Gain': model.feature_importance('gain')
    }).sort_values('Gain', ascending=False)
    
    print("\n特征重要性 (Top 10):")
    print(importance.head(10).to_string(index=False))
    
    return model

if HAS_LGB:
    lgb_model = lightgbm_stock_prediction()
```

### 5.5.3 练习题

**练习1：** 证明Bagging的方差公式 $\text{Var}_{Bagging} = \rho \sigma^2 + \frac{1-\rho}{B} \sigma^2$，并解释为什么降低基模型之间的相关性 $\rho$ 能提高Bagging的效果。

**练习2：** 比较随机森林和XGBoost在以下方面的差异：
- 偏差-方差权衡
- 对过拟合的敏感度
- 训练速度
- 参数调优难度

**练习3：** 编写Python代码，从零实现AdaBoost算法（使用决策桩作为弱分类器），并与sklearn的AdaBoostClassifier对比。

**练习4：** 推导XGBoost的分裂增益公式，并解释正则化参数 $\gamma$ 和 $\lambda$ 如何控制树的复杂度。

**练习5：** 使用模拟数据，比较随机森林、XGBoost和LightGBM在股票涨跌预测任务中的表现，并进行统计显著性检验。

### 5.5.4 练习题参考答案

**练习1参考答案：**

设 $B$ 个基模型的预测为 $h_1(\mathbf{x}), h_2(\mathbf{x}), \ldots, h_B(\mathbf{x})$，真实值为 $f(\mathbf{x})$。

每个基模型的预测误差为 $\epsilon_b = h_b(\mathbf{x}) - f(\mathbf{x})$，满足：
- $\mathbb{E}[\epsilon_b] = 0$（无偏）
- $\text{Var}(\epsilon_b) = \sigma^2$
- $\text{Cov}(\epsilon_b, \epsilon_{b'}) = \rho \sigma^2$（$b \neq b'$）

Bagging的预测为 $\hat{f}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})$。

Bagging的预测误差为：

$$
\hat{\epsilon} = \hat{f}(\mathbf{x}) - f(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \epsilon_b
$$

方差为：

$$
\text{Var}(\hat{\epsilon}) = \text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} \epsilon_b\right) = \frac{1}{B^2}\left[\sum_{b=1}^{B}\text{Var}(\epsilon_b) + \sum_{b \neq b'}\text{Cov}(\epsilon_b, \epsilon_{b'})\right]
$$

$$
= \frac{1}{B^2}\left[B\sigma^2 + B(B-1)\rho\sigma^2\right] = \frac{\sigma^2}{B} + \frac{B-1}{B}\rho\sigma^2 = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2
$$

当 $B \to \infty$ 时，$\text{Var} \to \rho\sigma^2$。因此，降低 $\rho$ 可以降低Bagging的方差下限。随机森林通过特征随机选择来降低 $\rho$。

**练习2参考答案：**

| 维度 | 随机森林 | XGBoost |
|------|---------|---------|
| **偏差-方差** | 低偏差，通过Bagging降低方差 | 通过Boosting逐步降低偏差 |
| **过拟合** | 相对鲁棒（Bagging+随机特征） | 容易过拟合（需要early stopping） |
| **训练速度** | 可并行（树之间独立） | 序列化训练（树之间依赖） |
| **参数调优** | 相对简单（主要调n_estimators, max_depth） | 较复杂（学习率、正则化、early stopping等） |
| **特征交互** | 隐式（通过树深度） | 显式（逐步学习残差） |
| **适用场景** | 高维数据、噪声大 | 中等维度、信号相对强 |

**练习3参考答案：**

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

class AdaBoostFromScratch:
    """从零实现AdaBoost"""
    
    def __init__(self, n_estimators=50, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.alphas = []
        self.models = []
    
    def fit(self, X, y):
        n_samples = X.shape[0]
        y = np.where(y == 0, -1, 1)  # 转换为{-1, +1}
        
        # 初始化权重
        w = np.ones(n_samples) / n_samples
        
        for m in range(self.n_estimators):
            # 训练决策桩（深度为1的决策树）
            stump = DecisionTreeClassifier(max_depth=1, random_state=42)
            stump.fit(X, y, sample_weight=w)
            
            # 预测
            y_pred = stump.predict(X)
            
            # 计算加权错误率
            err = np.sum(w * (y_pred != y)) / np.sum(w)
            
            if err >= 0.5:
                break  # 停止如果错误率太高
            
            # 计算分类器权重
            alpha = self.learning_rate * 0.5 * np.log((1 - err) / err)
            
            # 更新样本权重
            w *= np.exp(-alpha * y * y_pred)
            w /= np.sum(w)  # 归一化
            
            self.models.append(stump)
            self.alphas.append(alpha)
        
        return self
    
    def predict(self, X):
        # 加权投票
        y_pred = np.zeros(X.shape[0])
        for alpha, model in zip(self.alphas, self.models):
            y_pred += alpha * model.predict(X)
        return (np.sign(y_pred) > 0).astype(int)

# 测试
np.random.seed(42)
X, y = make_classification(n_samples=500, n_features=10, random_state=42)

my_adaboost = AdaBoostFromScratch(n_estimators=50)
my_adaboost.fit(X, y)
y_pred_my = my_adaboost.predict(X)

sk_adaboost = AdaBoostClassifier(n_estimators=50, random_state=42)
sk_adaboost.fit(X, y)
y_pred_sk = sk_adaboost.predict(X)

print(f"自实现AdaBoost准确率: {accuracy_score(y, y_pred_my):.4f}")
print(f"sklearn AdaBoost准确率: {accuracy_score(y, y_pred_sk):.4f}")
```

**练习4参考答案：**

XGBoost分裂增益公式的推导：

考虑将一个叶子节点分裂为左子节点 $L$ 和右子节点 $R$。分裂前的目标值为：

$$
\text{Obj}_{before} = \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} + \gamma
$$

分裂后的目标值为：

$$
\text{Obj}_{after} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} + 2\gamma
$$

分裂增益 = 分裂前 - 分裂后：

$$
\text{Gain} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} - \gamma
$$

参数作用：
- $\gamma$：控制分裂的"成本"。只有当增益超过 $\gamma$ 时才分裂。增大 $\gamma$ 会产生更简单的树，防止过拟合。
- $\lambda$：控制叶子权重的L2正则化。增大 $\lambda$ 会使叶子权重更平滑，防止极端预测值。

**练习5参考答案：**

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
from scipy import stats

try:
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    HAS_ALL = True
except ImportError:
    HAS_ALL = False

def compare_ensemble_models():
    """比较集成模型"""
    np.random.seed(42)
    
    n_days = 2000
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = pd.Series(100 * np.cumprod(1 + returns))
    
    features = pd.DataFrame()
    for w in [5, 10, 20, 60]:
        features[f'ret_{w}d'] = prices.pct_change(w)
        features[f'vol_{w}d'] = prices.pct_change().rolling(w).std()
    
    labels = (prices.pct_change(5).shift(-5) > 0).astype(int)
    valid = ~features.isnull().any(axis=1) & ~labels.isnull()
    X, y = features[valid].values, labels[valid].values
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    results = {'RF': [], 'XGB': [], 'LGB': []}
    
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        
        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, 
                                      random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        results['RF'].append(roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]))
        
        if HAS_ALL:
            # XGBoost
            xgb = XGBClassifier(n_estimators=100, max_depth=4, 
                                 learning_rate=0.05, random_state=42,
                                 use_label_encoder=False, eval_metric='logloss')
            xgb.fit(X_tr, y_tr)
            results['XGB'].append(roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1]))
            
            # LightGBM
            lgb = LGBMClassifier(n_estimators=100, max_depth=4,
                                   learning_rate=0.05, random_state=42, verbose=-1)
            lgb.fit(X_tr, y_tr)
            results['LGB'].append(roc_auc_score(y_te, lgb.predict_proba(X_te)[:, 1]))
    
    print("集成模型比较 (5折时序CV AUC):")
    print(f"{'模型':<15} {'均值':<10} {'标准差':<10}")
    for name, scores in results.items():
        if scores:
            print(f"{name:<15} {np.mean(scores):<10.4f} {np.std(scores):<10.4f}")
    
    # 统计显著性检验（配对t检验）
    if HAS_ALL and len(results['RF']) > 0:
        t_stat, p_val = stats.ttest_rel(results['RF'], results['XGB'])
        print(f"\nRF vs XGB: t={t_stat:.3f}, p={p_val:.4f}")
        t_stat, p_val = stats.ttest_rel(results['XGB'], results['LGB'])
        print(f"XGB vs LGB: t={t_stat:.3f}, p={p_val:.4f}")

compare_ensemble_models()
```

---
 
## 5.6 无监督学习

### 5.6.1 K-Means聚类

**1. 数学原理（K-Means算法、收敛性）**

K-Means是最经典的聚类算法，目标是将 $N$ 个样本分成 $K$ 个簇，使得簇内平方和（WCSS）最小化。

**目标函数：**

$$
\min_{\mathbf{C}, \boldsymbol{\mu}} J = \sum_{k=1}^{K} \sum_{i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2
$$

**算法步骤（Lloyd算法）：**

1. **初始化**：随机选择 $K$ 个初始中心
2. **分配步骤**：将每个样本分配到最近的中心
3. **更新步骤**：重新计算每个簇的中心为簇内均值
4. 重复步骤2-3直到收敛

**收敛性**：K-Means保证收敛到局部最优，因为每步都不增加 $J$，且 $J \geq 0$。

**K-Means++初始化**：选择相互远离的初始中心，显著改善结果。

**2. Python实现**

```python
"""
5.6.1 K-Means聚类在股票分析中的应用
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def kmeans_stock_clustering():
    np.random.seed(42)
    n_stocks, n_days = 50, 500
    
    # 生成有行业结构的收益率
    industry_factors = np.random.randn(n_days, 5) * 0.01
    stock_loadings = np.random.randn(n_stocks, 5) * 0.5
    stock_returns = stock_loadings @ industry_factors.T + np.random.normal(0, 0.02, (n_stocks, n_days))
    
    features = pd.DataFrame({
        'mean_return': stock_returns.mean(axis=1),
        'volatility': stock_returns.std(axis=1),
        'skewness': pd.DataFrame(stock_returns).skew(axis=1).values,
    })
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    
    # 肘部法则选择K
    k_range = range(2, 11)
    wcss = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_ for k in k_range]
    
    optimal_k = 5
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    features['cluster'] = labels
    
    print(f"K-Means聚类结果 (K={optimal_k}):")
    for c in range(optimal_k):
        mask = features['cluster'] == c
        print(f"  簇{c}: {mask.sum()}只股票, 平均收益={features.loc[mask,'mean_return'].mean():.4f}")

kmeans_stock_clustering()
```

### 5.6.2 层次聚类

层次聚类构建聚类树（树状图），不需要预先指定簇数。

```python
"""
5.6.2 层次聚类
"""
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

np.random.seed(42)
n_stocks, n_days = 20, 252
industry_returns = np.random.randn(n_days, 4) * 0.01
loadings = np.random.randn(n_stocks, 4)
loadings[0:5, 0] = 2.0
stock_returns = loadings @ industry_returns.T + np.random.normal(0, 0.015, (n_stocks, n_days))

corr_matrix = np.corrcoef(stock_returns)
distance = 1 - corr_matrix
np.fill_diagonal(distance, 0)

fig, ax = plt.subplots(figsize=(12, 6))
Z = linkage(distance, method='ward')
dendrogram(Z, ax=ax, leaf_rotation=90)
ax.set_title('股票层次聚类树状图')
plt.tight_layout()
plt.show()
```

### 5.6.3 PCA（主成分分析）

**数学推导：**

给定中心化数据 $\mathbf{X} \in \mathbb{R}^{N \times p}$，协方差矩阵 $\boldsymbol{\Sigma} = \frac{1}{N-1} \mathbf{X}^T \mathbf{X}$。

PCA求解特征值问题：$\boldsymbol{\Sigma}\mathbf{w} = \lambda\mathbf{w}$

方差解释比例：$\text{Ratio}_k = \frac{\lambda_k}{\sum_j \lambda_j}$

```python
"""
5.6.3 PCA因子降维
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n_stocks, n_days, n_factors = 100, 252, 5
factor_returns = np.random.randn(n_days, n_factors) * 0.01
loadings = np.random.randn(n_stocks, n_factors) * 0.3
stock_returns = loadings @ factor_returns.T + np.random.normal(0, 0.02, (n_stocks, n_days))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(stock_returns.T)

pca = PCA()
pca.fit(X_scaled)

cumvar = np.cumsum(pca.explained_variance_ratio_)
n_90 = np.argmax(cumvar >= 0.90) + 1
print(f"解释90%方差需要 {n_90} 个主成分")
for i in range(10):
    print(f"PC{i+1}: {pca.explained_variance_ratio_[i]*100:.2f}% (累计: {cumvar[i]*100:.2f}%)")
```

### 5.6.4 自编码器（Autoencoder）

自编码器通过编码器-解码器结构学习数据的低维表示。

```python
"""
5.6.4 自编码器
"""
import numpy as np
import torch.nn as nn

class Autoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, encoding_dim))
        self.decoder = nn.Sequential(nn.Linear(encoding_dim, 64), nn.ReLU(), nn.Linear(64, input_dim))
    def forward(self, x):
        return self.decoder(self.encoder(x))
```

### 5.6.5 练习题

**练习1：** 证明K-Means的分配步骤和更新步骤都不会增加目标函数 $J$。

**练习2：** 使用PCA对股票收益率矩阵降维，分析前几个主成分的经济含义。

**练习3：** 比较PCA和自编码器在特征提取方面的异同。

### 5.6.6 练习题参考答案

**练习1：** 分配步骤将样本分配到最近中心，该样本的平方距离不增；更新步骤中，新中心是簇内均值，是最小二乘最优解，簇内平方和不增。

**练习2：** 第一主成分通常对应市场因子（所有股票同涨同跌），后续主成分对应行业因子或风格因子。

**练习3：** PCA是线性方法，计算快，可解释性强；自编码器是非线性方法，能捕捉复杂模式，但计算慢，可解释性差。

---

## 5.7 深度学习

### 5.7.1 神经网络基础

**1. 激活函数**

| 激活函数 | 公式 | 特点 |
|---------|------|------|
| ReLU | $\max(0, z)$ | 计算快，缓解梯度消失 |
| Sigmoid | $\frac{1}{1+e^{-z}}$ | 输出(0,1)，梯度消失 |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | 输出(-1,1)，零中心 |
| GELU | $z\Phi(z)$ | Transformer中使用 |

**2. 反向传播算法**

误差信号递推：$\boldsymbol{\delta}^{(l)} = (\mathbf{W}^{(l+1)})^T \boldsymbol{\delta}^{(l+1)} \odot \sigma'(\mathbf{z}^{(l)})$

参数梯度：$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{a}^{(l-1)})^T$

**3. Adam优化器**

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

$$
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t
$$

### 5.7.2 LSTM（长短期记忆网络）

**门控机制：**

$$
\mathbf{f}_t = \sigma(\mathbf{W}_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f) \quad \text{(遗忘门)}
$$

$$
\mathbf{i}_t = \sigma(\mathbf{W}_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i) \quad \text{(输入门)}
$$

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \quad \text{(细胞状态更新)}
$$

$$
\mathbf{o}_t = \sigma(\mathbf{W}_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o) \quad \text{(输出门)}
$$

$$
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

**为什么LSTM能缓解梯度消失？** 细胞状态更新是加法操作，当遗忘门 $\approx 1$ 时梯度几乎不衰减。

**Python实现：**

```python
"""
5.7.2 LSTM股价预测
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, output_dim))
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def lstm_stock_prediction():
    np.random.seed(42)
    torch.manual_seed(42)
    
    n_days = 1500
    returns = np.random.normal(0.0003, 0.02, n_days)
    prices = 100 * np.cumprod(1 + returns)
    
    # 特征
    features = np.zeros((n_days, 5))
    features[:, 0] = returns
    for i, w in enumerate([5, 10, 20]):
        ret_series = pd.Series(prices).pct_change(w).fillna(0).values
        features[:, i+1] = ret_series
    
    labels = np.roll(returns, -5); labels[-5:] = 0
    
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(features)
    
    seq_length = 20
    X_seq, y_seq = create_sequences(X_scaled, seq_length)
    
    split = int(len(X_seq) * 0.7)
    X_train = torch.FloatTensor(X_seq[:split])
    y_train = torch.FloatTensor(y_seq[:split])
    X_test = torch.FloatTensor(X_seq[split:])
    y_test = torch.FloatTensor(y_seq[split:])
    
    model = LSTMModel(5, 64, 2, 1, 0.2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    train_ds = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
    
    for epoch in range(50):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b).squeeze(), y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if (epoch+1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_test).squeeze(), y_test)
            print(f"Epoch {epoch+1}, Val Loss: {val_loss:.6f}")

lstm_stock_prediction()
```

### 5.7.3 Transformer

**自注意力机制：**

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}
$$

**多头注意力：**

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\mathbf{W}^O
$$

**位置编码：**

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

```python
"""
5.7.3 Transformer时间序列预测
"""
import numpy as np
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, n_layers, output_dim, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, 
                                                      dim_feedforward=d_model*4, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, output_dim))
    
    def forward(self, x):
        x = self.pos_encoding(self.input_proj(x))
        x = self.transformer(x)
        return self.fc(x[:, -1, :])
```

### 5.7.4 练习题

**练习1：** 推导反向传播中隐藏层误差的递推公式。

**练习2：** 比较LSTM和GRU的参数数量和适用场景。

**练习3：** 解释为什么Transformer注意力中需要除以 $\sqrt{d_k}$。

### 5.7.5 练习题参考答案

**练习1：** 由链式法则：$\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}} \odot \sigma'(\mathbf{z}^{(l)})$，其中 $\frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}} = \boldsymbol{\delta}^{(l+1)} (\mathbf{W}^{(l+1)})^T$，合并得递推公式。

**练习2：** GRU参数约为LSTM的75%，训练更快。LSTM更适合需要精确记忆长距离信息的任务，GRU更适合数据量较小或需要快速训练的场景。

**练习3：** 当 $d_k$ 较大时，点积方差为 $d_k$，softmax输入值很大导致梯度消失。除以 $\sqrt{d_k}$ 将方差归一化为1。

---

## 5.8 模型评估与验证

### 5.8.1 金融模型评估的特殊性

金融模型评估必须考虑：时序依赖性、非平稳性、低信噪比、交易成本。

### 5.8.2 时序交叉验证

**Purged K-Fold CV**：在训练集和验证集之间添加清洗期，防止信息泄漏。

```python
"""
5.8.2 时序交叉验证
"""
import numpy as np

class PurgedKFold:
    def __init__(self, n_splits=5, pct_purge=0.01, pct_embargo=0.01):
        self.n_splits = n_splits
        self.pct_purge = pct_purge
        self.pct_embargo = pct_embargo
    
    def split(self, X, y=None):
        n = len(X)
        fold_size = n // self.n_splits
        purge = int(n * self.pct_purge)
        folds = []
        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = (i+1) * fold_size if i < self.n_splits-1 else n
            train_end = test_start - purge
            if train_end > 0:
                folds.append((np.arange(train_end), np.arange(test_start, test_end)))
        return folds
```

### 5.8.3 评估指标

**IC（Information Coefficient）：** $\text{IC}_t = \text{corr}(\hat{y}_{i,t}, y_{i,t})$

**Rank IC：** $\text{Rank IC}_t = \text{Spearman}(\text{rank}(\hat{y}_{i,t}), \text{rank}(y_{i,t}))$

Rank IC对异常值更鲁棒，是业界更常用的指标。

### 5.8.4 过拟合检测

```python
"""
5.8.4 过拟合检测
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

np.random.seed(42)
n = 2000
X = np.random.randn(n, 20)
y = (0.3*X[:,0] - 0.2*X[:,1] + np.random.normal(0, 0.5, n) > 0).astype(int)

split = int(n * 0.7)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

for name, kwargs in [('Simple', {'max_depth':2, 'n_estimators':10}),
                      ('Medium', {'max_depth':5, 'n_estimators':100}),
                      ('Complex', {'max_depth':None, 'n_estimators':500})]:
    model = RandomForestClassifier(random_state=42, n_jobs=-1, **kwargs)
    model.fit(X_train, y_train)
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name:<10}: Train AUC={train_auc:.4f}, Test AUC={test_auc:.4f}, Gap={train_auc-test_auc:.4f}")
```

### 5.8.5 练习题

**练习1：** 为什么AUC=0.55可能比AUC=0.70更有实际意义？

**练习2：** 实现IC和Rank IC的计算函数。

### 5.8.6 练习题参考答案

**练习1：** AUC=0.70可能是过拟合结果，样本外表现差。AUC=0.55虽然低，但如果稳定存在且考虑交易成本后仍能盈利，则更有意义。关键是（AUC-0.5）与交易成本的比较。

**练习2：**

```python
from scipy.stats import spearmanr
import numpy as np

def calculate_ic(y_true, y_pred):
    ic = np.corrcoef(y_true, y_pred)[0, 1]
    rank_ic, _ = spearmanr(y_true, y_pred)
    return ic, rank_ic
```

---

## 5.9 完整实战项目：机器学习多因子选股策略

### 5.9.1 项目概述

本项目实现完整的机器学习多因子选股策略：数据获取 -> 特征工程 -> 模型训练 -> 回测 -> 绩效分析。

### 5.9.2 完整可运行代码

```python
"""
5.9 完整实战项目：机器学习多因子选股策略
"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 第一部分：数据生成
# ============================================================
def generate_stock_data(n_stocks=50, n_days=1000, seed=42):
    """生成模拟A股数据"""
    np.random.seed(seed)
    dates = pd.bdate_range('2019-01-01', periods=n_days)
    stock_ids = [f'SHK{i:06d}' for i in range(1, n_stocks+1)]
    
    all_data = []
    for sid in stock_ids:
        annual_ret = np.random.uniform(-0.1, 0.3)
        annual_vol = np.random.uniform(0.15, 0.6)
        daily_ret = annual_ret / 252
        daily_vol = annual_vol / np.sqrt(252)
        
        returns = np.zeros(n_days)
        var = np.zeros(n_days)
        var[0] = daily_vol**2
        for t in range(1, n_days):
            var[t] = 0.000001 + 0.1*returns[t-1]**2 + 0.85*var[t-1]
            returns[t] = daily_ret + np.random.normal(0, np.sqrt(var[t]))
        
        prices = 100 * np.cumprod(1 + returns)
        
        all_data.append(pd.DataFrame({
            'date': dates, 'stock_id': sid,
            'close': prices,
            'volume': np.random.randint(1e5, 1e7, n_days).astype(float),
            'pe': prices / np.random.uniform(0.1, 5.0),
            'pb': prices / np.random.uniform(2, 30),
            'roe': np.random.uniform(0.05, 0.3),
        }))
    
    return pd.concat(all_data, ignore_index=True)

# ============================================================
# 第二部分：特征工程
# ============================================================
def build_features(df):
    """构建技术指标和基本面因子"""
    df = df.sort_values(['stock_id', 'date']).copy()
    features = pd.DataFrame()
    
    # 技术指标
    for w in [1, 5, 10, 20]:
        features[f'ret_{w}d'] = df.groupby('stock_id')['close'].pct_change(w).values
    
    for w in [5, 10, 20, 60]:
        features[f'vol_{w}d'] = (df.groupby('stock_id')['close']
                                  .pct_change().groupby(df['stock_id'])
                                  .rolling(w).std().reset_index(level=0, drop=True).values * np.sqrt(252))
    
    for w in [5, 10, 20, 60]:
        sma = df.groupby('stock_id')['close'].rolling(w).mean().reset_index(level=0, drop=True)
        features[f'mom_{w}d'] = (df['close'] / sma - 1).values
    
    # RSI
    delta = df.groupby('stock_id')['close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.groupby(df['stock_id']).ewm(span=14).mean().reset_index(level=0, drop=True)
    avg_loss = loss.groupby(df['stock_id']).ewm(span=14).mean().reset_index(level=0, drop=True)
    features['rsi'] = (100 - (100 / (1 + avg_gain / avg_loss))).values
    
    # MACD
    ema12 = df.groupby('stock_id')['close'].ewm(span=12).mean().reset_index(level=0, drop=True)
    ema26 = df.groupby('stock_id')['close'].ewm(span=26).mean().reset_index(level=0, drop=True)
    features['macd'] = (ema12 - ema26).values
    
    # 成交量比率
    vol_sma = df.groupby('stock_id')['volume'].rolling(20).mean().reset_index(level=0, drop=True)
    features['vol_ratio'] = (df['volume'] / vol_sma).values
    
    # 基本面
    features['pe'] = df['pe'].values
    features['pb'] = df['pb'].values
    features['roe'] = df['roe'].values
    
    features['date'] = df['date'].values
    features['stock_id'] = df['stock_id'].values
    
    return features

def build_labels(df, forward_days=5):
    """构建标签"""
    labels = (df.groupby('stock_id')['close']
              .pct_change(forward_days).shift(-forward_days)
              .groupby(df['stock_id']).shift(-1).values)
    return (labels > 0).astype(int)

# ============================================================
# 第三部分：模型训练
# ============================================================
def train_and_evaluate():
    """完整流程"""
    print("=" * 60)
    print("机器学习多因子选股策略")
    print("=" * 60)
    
    # 1. 数据
    print("\n[1/5] 生成数据...")
    df = generate_stock_data(n_stocks=50, n_days=1000)
    
    # 2. 特征
    print("[2/5] 特征工程...")
    features = build_features(df)
    labels = build_labels(df)
    features['label'] = labels
    
    feature_cols = [c for c in features.columns if c not in ['date', 'stock_id', 'label']]
    features_clean = features.dropna(subset=feature_cols + ['label'])
    
    print(f"  特征数: {len(feature_cols)}, 样本数: {len(features_clean)}")
    
    # 3. 时序分割
    print("[3/5] 数据分割...")
    dates_sorted = features_clean['date'].sort_values().unique()
    n_d = len(dates_sorted)
    train_d, val_d, test_d = dates_sorted[:int(n_d*0.6)], dates_sorted[int(n_d*0.6):int(n_d*0.8)], dates_sorted[int(n_d*0.8):]
    
    train_mask = features_clean['date'].isin(train_d)
    val_mask = features_clean['date'].isin(val_d)
    test_mask = features_clean['date'].isin(test_d)
    
    X_train = features_clean.loc[train_mask, feature_cols].values
    y_train = features_clean.loc[train_mask, 'label'].values
    X_val = features_clean.loc[val_mask, feature_cols].values
    y_val = features_clean.loc[val_mask, 'label'].values
    X_test = features_clean.loc[test_mask, feature_cols].values
    y_test = features_clean.loc[test_mask, 'label'].values
    
    # 4. 训练
    print("[4/5] 训练模型...")
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, accuracy_score
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42),
    }
    
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, use_label_encoder=False, eval_metric='logloss')
    except: pass
    
    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    except: pass
    
    best_auc = 0
    best_name = ''
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val_s)[:, 1])
        print(f"  {name}: Val AUC = {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            best_name = name
            best_model = model
    
    print(f"\n  最佳模型: {best_name} (AUC = {best_auc:.4f})")
    
    # 5. 测试评估
    print("[5/5] 测试评估...")
    y_pred = best_model.predict(X_test_s)
    y_prob = best_model.predict_proba(X_test_s)[:, 1]
    
    print(f"  测试集准确率: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  测试集AUC:    {roc_auc_score(y_test, y_prob):.4f}")
    
    # 特征重要性
    if hasattr(best_model, 'feature_importances_'):
        imp = pd.DataFrame({'Feature': feature_cols, 'Importance': best_model.feature_importances_})
        imp = imp.sort_values('Importance', ascending=False)
        print("\n  特征重要性 Top 10:")
        print(imp.head(10).to_string(index=False))
    
    return best_model, scaler, feature_cols

if __name__ == '__main__':
    model, scaler, feature_cols = train_and_evaluate()
```

### 5.9.3 练习题

**练习1：** 在策略中添加滚动重训练机制，分析重训练频率对表现的影响。

**练习2：** 实现基于排名的多空策略（做多top 10%，做空bottom 10%）。

**练习3：** 添加交易成本、滑点到回测中，分析策略的实际盈利能力。

### 5.9.4 练习题参考答案

**练习1：** 每月重新训练模型，使用过去12个月的数据。对比不同重训练频率（周/月/季）的AUC和收益。

**练习2：**

```python
def long_short_strategy(signals, returns, top_pct=0.1):
    data = signals.merge(returns, on=['date', 'stock_id'])
    daily_rets = []
    for date in data['date'].unique():
        day = data[data['date'] == date].copy()
        day['rank'] = day['signal'].rank(pct=True)
        long_ret = day[day['rank'] >= 1-top_pct]['return'].mean()
        short_ret = day[day['rank'] <= top_pct]['return'].mean()
        daily_rets.append(long_ret - short_ret)
    return pd.Series(daily_rets)
```

**练习3：** 在回测中添加：佣金（万分之三）、滑点（万分之五）、印花税（千分之一），计算净收益和夏普比率。

---

## 总结

本模块系统讲解了数据科学与机器学习在量化金融中的应用，涵盖：

1. **机器学习基础**：金融数据特殊性、常见陷阱
2. **特征工程**：技术指标、基本面因子、特征选择
3. **经典模型**：线性模型、分类模型、集成方法
4. **无监督学习**：聚类、PCA、自编码器
5. **深度学习**：LSTM、Transformer
6. **模型评估**：时序交叉验证、金融评估指标
7. **实战项目**：完整多因子选股策略

**学习建议：** 先理解数学原理，再动手实现代码；从简单模型开始，逐步增加复杂度；始终使用时序交叉验证。

**推荐阅读：**
- Marcos Lopez de Prado, "Advances in Financial Machine Learning"
- Sebastiani Raschka, "Python Machine Learning"
- Ian Goodfellow et al., "Deep Learning"

---

> **版权声明：** 本教程仅供学习参考，不构成任何投资建议。
