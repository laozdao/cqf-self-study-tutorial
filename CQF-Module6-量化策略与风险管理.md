# CQF 自学教程 — Module 6: 量化交易策略与风险管理

> **模块定位**：本模块是 CQF 课程体系中**最核心的实战模块**，将前面学到的随机微积分、数值方法、统计模型等理论知识，全面应用于量化交易策略的设计、回测与风险管理之中。完成本模块后，你将具备独立开发、回测和评估量化交易策略的完整能力。

> **前置知识**：Module 1-5 的数学基础（微积分、线性代数、概率统计、随机过程）、Python 编程基础、pandas/numpy 数据处理能力。

> **学习目标**：
> 1. 理解量化交易策略的主要分类与适用场景
> 2. 掌握趋势跟踪、均值回归、统计套利、因子投资等核心策略的数学原理与 Python 实现
> 3. 能够构建完整的回测框架，避免常见偏差
> 4. 掌握绩效评估指标体系
> 5. 熟练运用 VaR、压力测试、仓位管理等风险管理工具
> 6. 能够独立开发多策略组合系统

---

## 目录

- [6.1 量化交易概述](#61-量化交易概述)
- [6.2 趋势跟踪策略](#62-趋势跟踪策略)
- [6.3 均值回归策略](#63-均值回归策略)
- [6.4 统计套利](#64-统计套利)
- [6.5 因子投资](#65-因子投资)
- [6.6 回测框架](#66-回测框架)
- [6.7 绩效评估](#67-绩效评估)
- [6.8 风险管理](#68-风险管理)
- [6.9 完整实战项目：多策略组合系统](#69-完整实战项目多策略组合系统)

---

## 6.1 量化交易概述

### 6.1.1 什么是量化交易

**量化交易（Quantitative Trading）** 是指利用数学模型、统计方法和计算机算法来识别交易机会、生成交易信号、执行交易决策并管理风险的系统性投资方法。其核心思想是：**将投资决策从人的主观判断转化为可验证、可重复、可优化的数学规则**。

#### 量化交易的本质

量化交易的本质可以概括为以下公式：

$$
\text{交易决策} = f(\text{数据}, \text{模型}, \text{规则}, \text{约束})
$$

其中：
- **数据（Data）**：市场价格、成交量、财务数据、另类数据等
- **模型（Model）**：统计模型、机器学习模型、经济模型等
- **规则（Rules）**：进出场条件、仓位管理规则、止损规则等
- **约束（Constraints）**：风险限额、资金约束、监管约束等

#### 量化交易 vs 主观交易

| 维度 | 量化交易 | 主观交易 |
|------|----------|----------|
| 决策依据 | 数学模型与规则 | 经验与直觉 |
| 可重复性 | 高，策略可精确复现 | 低，受情绪影响 |
| 风险控制 | 系统化、自动化 | 依赖纪律 |
| 容量 | 可扩展到大量标的 | 受限于人力 |
| 情绪影响 | 极小 | 较大 |
| 研发成本 | 高（技术、数据、人才） | 相对较低 |

#### 量化交易的发展历程

1. **1970s**：Black-Scholes 期权定价模型诞生，开创了金融工程的先河
2. **1980s**：Tiger Management 等早期量化对冲基金出现
3. **1990s**：LTCM（长期资本管理公司）将量化策略推向巅峰（也因过度杠杆而崩溃）
4. **2000s**：高频交易兴起，文艺复兴科技（Renaissance Technologies）的 Medallion 基金成为传奇
5. **2010s**：机器学习与大数据进入量化领域，另类数据兴起
6. **2020s**：深度学习、NLP、强化学习在量化交易中的应用日益成熟

#### 量化交易的数学基础

量化交易建立在以下几个核心数学理论之上：

**1. 有效市场假说（EMH）**

$$
E[P_{t+1} | I_t] = P_t
$$

其中 $P_t$ 为时刻 $t$ 的价格，$I_t$ 为时刻 $t$ 可获得的所有信息。EMH 认为价格完全反映了所有可得信息，因此无法通过分析获得超额收益。量化交易策略本质上是在寻找 EMH 的失效之处。

**2. 随机游走理论**

$$
P_{t+1} = P_t + \epsilon_{t+1}, \quad \epsilon_{t+1} \sim \text{i.i.d.}(0, \sigma^2)
$$

如果价格服从随机游走，则任何技术分析策略都无法获得超额收益。量化策略的盈利前提是价格**不完全**服从随机游走。

**3. 套利定价理论（APT）**

$$
E[R_i] = R_f + \sum_{k=1}^{K} \beta_{ik} \cdot E[F_k]
$$

其中 $R_i$ 为资产 $i$ 的收益率，$R_f$ 为无风险利率，$F_k$ 为第 $k$ 个因子，$\beta_{ik}$ 为资产 $i$ 对因子 $k$ 的敏感度。APT 为因子投资提供了理论基础。

### 6.1.2 量化交易策略分类

量化交易策略可以从多个维度进行分类。以下是最常见的分类方式：

#### 按信号来源分类

```
量化交易策略
├── 趋势跟踪（Trend Following）
├── 均值回归（Mean Reversion）
├── 统计套利（Statistical Arbitrage）
├── 因子投资（Factor Investing）
├── 高频交易（High-Frequency Trading）
└── 做市策略（Market Making）
```

#### 1. 趋势跟踪（Trend Following）

**核心思想**："趋势是你的朋友"——当价格形成明确趋势时，跟随趋势方向交易。

**数学表达**：

趋势跟踪策略假设价格存在**动量效应（Momentum Effect）**：

$$
E[R_{t+1} | R_t > 0, R_{t-1} > 0, \ldots, R_{t-n} > 0] > 0
$$

即过去上涨的资产倾向于继续上涨（短期到中期）。

**典型特征**：
- 盈亏比高（大趋势产生大利润），但胜率较低（通常 30%-50%）
- 适合趋势明显的市场（商品期货、外汇）
- 需要严格的止损机制
- 持仓时间：中短期（数天到数月）

**代表策略**：移动平均线交叉、MACD、布林带突破、海龟交易法则

#### 2. 均值回归（Mean Reversion）

**核心思想**：价格偏离均值后会回归均值——"涨多了会跌，跌多了会涨"。

**数学表达**：

均值回归假设价格服从**Ornstein-Uhlenbeck 过程**：

$$
dX_t = \theta(\mu - X_t)dt + \sigma dW_t
$$

其中 $\theta$ 为均值回归速度，$\mu$ 为长期均值，$\sigma$ 为波动率。当 $X_t$ 偏离 $\mu$ 时，存在一个将其拉回 $\mu$ 的力。

**典型特征**：
- 胜率较高（通常 55%-70%），但盈亏比较低
- 适合震荡市场
- 需要判断市场状态（趋势 vs 震荡）
- 持仓时间：短期（数小时到数天）

**代表策略**：RSI、布林带均值回归、配对交易

#### 3. 统计套利（Statistical Arbitrage）

**核心思想**：利用两个或多个资产之间的统计关系（如协整关系）进行套利。

**数学表达**：

如果两个价格序列 $P_{1,t}$ 和 $P_{2,t}$ 存在协整关系：

$$
P_{1,t} - \beta P_{2,t} = \epsilon_t, \quad \epsilon_t \sim I(0)
$$

则当价差 $\epsilon_t$ 偏离均值时，可以做多低估一方、做空高估一方。

**典型特征**：
- 市场中性（对冲掉系统性风险）
- 收益稳定但幅度有限
- 需要大量的统计检验
- 持仓时间：短期到中期

**代表策略**：配对交易、多腿统计套利

#### 4. 因子投资（Factor Investing）

**核心思想**：某些系统性风险因子可以解释资产的横截面收益差异，通过暴露于特定因子获取超额收益。

**数学表达**：

$$
R_i = \alpha_i + \sum_{k=1}^{K} \beta_{ik} F_k + \epsilon_i
$$

其中 $F_k$ 为第 $k$ 个因子（如市值、价值、动量等），$\beta_{ik}$ 为因子暴露。

**典型特征**：
- 基于经济学理论
- 持仓时间长（月度到年度调仓）
- 需要大量数据处理
- 适合大资金

**代表策略**：CAPM、Fama-French 三因子/五因子模型、多因子选股

#### 5. 高频交易（High-Frequency Trading, HFT）

**核心思想**：利用极短时间内的价格微观结构特征进行交易，通常持仓时间在毫秒到秒级别。

**数学表达**：

高频交易通常基于**订单簿微观结构模型**：

$$
\Delta P_t = \lambda \cdot \text{OI}_t + \epsilon_t
$$

其中 $\text{OI}_t$ 为订单不平衡（Order Imbalance），$\lambda$ 为价格冲击系数。

**典型特征**：
- 交易频率极高（毫秒级）
- 每笔利润极低（亚分级别）
- 依赖极低延迟的基础设施（共置服务器、FPGA）
- 研发和运维成本极高

#### 6. 做市策略（Market Making）

**核心思想**：同时提供买卖报价，赚取买卖价差（Bid-Ask Spread）。

**数学表达**：

做市商的期望利润：

$$
E[\pi] = \frac{s}{2} \cdot q - \lambda \cdot \sigma^2 \cdot q^2
$$

其中 $s$ 为买卖价差，$q$ 为持仓量，$\lambda$ 为库存风险厌恶系数，$\sigma^2$ 为价格方差。

**典型特征**：
- 提供流动性，赚取价差
- 面临存货风险和逆向选择风险
- 需要动态调整报价
- 适合流动性好的市场

#### 策略对比总结

| 策略类型 | 胜率 | 盈亏比 | 持仓周期 | 风险特征 | 适用市场 |
|----------|------|--------|----------|----------|----------|
| 趋势跟踪 | 30-50% | 3-10x | 中短期 | 回撤大 | 趋势市场 |
| 均值回归 | 55-70% | 0.5-1.5x | 短期 | 尾部风险 | 震荡市场 |
| 统计套利 | 60-70% | 1-2x | 短中期 | 模型风险 | 任意市场 |
| 因子投资 | 50-60% | 1-2x | 中长期 | 因子衰减 | 股票市场 |
| 高频交易 | 50-60% | 1.01-1.1x | 极短 | 技术风险 | 高流动性市场 |
| 做市策略 | 90%+ | 0.01-0.1x | 极短 | 存货风险 | 高流动性市场 |

### 6.1.3 量化交易系统的组成

一个完整的量化交易系统由四个核心层组成：

```
┌─────────────────────────────────────────────────────┐
│                   量化交易系统架构                      │
├─────────────────────────────────────────────────────┤
│                                                       │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌────────┐│
│  │ 数据层   │→│ 信号层   │→│ 执行层   │→│ 风控层  ││
│  │ Data    │  │ Signal  │  │ Execute │  │ Risk   ││
│  └─────────┘  └─────────┘  └─────────┘  └────────┘│
│                                                       │
└─────────────────────────────────────────────────────┘
```

#### 1. 数据层（Data Layer）

数据层负责数据的获取、清洗、存储和管理。

**核心功能**：
- **数据获取**：行情数据（OHLCV、Tick）、基本面数据、另类数据
- **数据清洗**：处理缺失值、异常值、复权处理
- **数据存储**：时序数据库（如 InfluxDB）、关系数据库
- **数据分发**：实时数据推送、历史数据查询

**Python 数据获取示例**：

```python
import numpy as np
import pandas as pd
import yfinance as yf  # 免费数据源
from datetime import datetime, timedelta

class DataLayer:
    """数据层：负责数据的获取与预处理"""

    def __init__(self):
        self.data_cache = {}

    def fetch_stock_data(self, symbol, start_date, end_date):
        """
        获取股票历史数据

        参数:
            symbol: 股票代码，如 'AAPL'
            start_date: 开始日期，如 '2020-01-01'
            end_date: 结束日期，如 '2024-12-31'
        返回:
            DataFrame 包含 Open, High, Low, Close, Volume
        """
        cache_key = f"{symbol}_{start_date}_{end_date}"
        if cache_key in self.data_cache:
            return self.data_cache[cache_key]

        # 使用 yfinance 获取数据
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_date, end=end_date)

        # 数据清洗
        df = self._clean_data(df)

        self.data_cache[cache_key] = df
        return df

    def fetch_multiple_stocks(self, symbols, start_date, end_date):
        """获取多只股票的数据"""
        data = {}
        for symbol in symbols:
            try:
                data[symbol] = self.fetch_stock_data(symbol, start_date, end_date)
            except Exception as e:
                print(f"获取 {symbol} 数据失败: {e}")
        return data

    def _clean_data(self, df):
        """数据清洗"""
        # 处理缺失值
        df = df.dropna()

        # 处理异常值（价格不能为负）
        for col in ['Open', 'High', 'Low', 'Close']:
            if col in df.columns:
                df = df[df[col] > 0]

        # 确保 High >= Low
        df = df[df['High'] >= df['Low']]

        # 计算复权因子（前复权）
        if 'Close' in df.columns:
            df['Adj_Close'] = df['Close']  # yfinance 已返回复权数据

        return df

    def get_returns(self, df, method='log'):
        """计算收益率"""
        if method == 'log':
            return np.log(df['Close'] / df['Close'].shift(1))
        else:
            return df['Close'].pct_change()


# 使用示例
if __name__ == "__main__":
    data_layer = DataLayer()
    df = data_layer.fetch_stock_data('AAPL', '2020-01-01', '2024-12-31')
    print(f"数据形状: {df.shape}")
    print(f"数据范围: {df.index[0]} 到 {df.index[-1]}")
    print(df.head())
```

#### 2. 信号层（Signal Layer）

信号层负责基于数据生成交易信号。

**核心功能**：
- **技术指标计算**：移动平均线、RSI、MACD、布林带等
- **因子计算**：动量因子、价值因子、波动率因子等
- **信号生成**：根据策略规则产生买入/卖出信号
- **信号过滤**：多重确认、信号强度评估

```python
class SignalLayer:
    """信号层：负责生成交易信号"""

    def __init__(self):
        self.signals = {}

    def generate_sma_cross_signal(self, df, fast_period=10, slow_period=30):
        """
        SMA交叉信号

        参数:
            df: 包含 Close 列的 DataFrame
            fast_period: 快速均线周期
            slow_period: 慢速均线周期
        返回:
            DataFrame 新增 'signal' 列 (1=买入, -1=卖出, 0=持有)
        """
        df = df.copy()
        df['SMA_fast'] = df['Close'].rolling(window=fast_period).mean()
        df['SMA_slow'] = df['Close'].rolling(window=slow_period).mean()

        # 生成信号
        df['signal'] = 0
        df.loc[df['SMA_fast'] > df['SMA_slow'], 'signal'] = 1   # 金叉 -> 买入
        df.loc[df['SMA_fast'] < df['SMA_slow'], 'signal'] = -1  # 死叉 -> 卖出

        # 信号变化点（实际交易信号）
        df['trade_signal'] = df['signal'].diff()
        df.loc[df['trade_signal'] == 2, 'trade_signal'] = 1    # 从-1到1
        df.loc[df['trade_signal'] == -2, 'trade_signal'] = -1   # 从1到-1

        return df

    def generate_rsi_signal(self, df, period=14, overbought=70, oversold=30):
        """
        RSI信号

        参数:
            df: 包含 Close 列的 DataFrame
            period: RSI 周期
            overbought: 超买阈值
            oversold: 超卖阈值
        """
        df = df.copy()
        delta = df['Close'].diff()

        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # 生成信号
        df['signal'] = 0
        df.loc[df['RSI'] < oversold, 'signal'] = 1      # 超卖 -> 买入
        df.loc[df['RSI'] > overbought, 'signal'] = -1     # 超买 -> 卖出

        return df
```

#### 3. 执行层（Execution Layer）

执行层负责将信号转化为实际的交易订单。

**核心功能**：
- **订单生成**：市价单、限价单、止损单
- **订单管理**：订单状态跟踪、撤单、改单
- **执行算法**：TWAP、VWAP、冰山订单等
- **滑点管理**：最小化市场冲击

```python
class ExecutionLayer:
    """执行层：负责订单执行"""

    def __init__(self, commission=0.001, slippage=0.0005):
        """
        参数:
            commission: 佣金费率（默认 0.1%）
            slippage: 滑点费率（默认 0.05%）
        """
        self.commission = commission
        self.slippage = slippage
        self.orders = []

    def execute_market_order(self, signal, price, quantity):
        """
        执行市价单

        参数:
            signal: 1=买入, -1=卖出
            price: 当前市场价格
            quantity: 交易数量
        返回:
            dict 包含执行详情
        """
        # 考虑滑点
        if signal == 1:
            exec_price = price * (1 + self.slippage)  # 买入时价格上滑
        else:
            exec_price = price * (1 - self.slippage)  # 卖出时价格下滑

        # 计算交易成本
        trade_value = exec_price * abs(quantity)
        commission_cost = trade_value * self.commission
        slippage_cost = abs(exec_price - price) * abs(quantity)

        order = {
            'signal': signal,
            'price': price,
            'exec_price': exec_price,
            'quantity': quantity,
            'commission': commission_cost,
            'slippage_cost': slippage_cost,
            'total_cost': commission_cost + slippage_cost,
            'timestamp': pd.Timestamp.now()
        }

        self.orders.append(order)
        return order

    def get_total_costs(self):
        """获取总交易成本"""
        if not self.orders:
            return 0
        return sum(o['total_cost'] for o in self.orders)
```

#### 4. 风控层（Risk Layer）

风控层负责监控和管理整体风险。

**核心功能**：
- **仓位限制**：单品种最大仓位、总仓位限制
- **止损管理**：固定止损、追踪止损
- **风险指标监控**：VaR、最大回撤、波动率
- **异常检测**：异常波动、流动性不足

```python
class RiskLayer:
    """风控层：负责风险管理"""

    def __init__(self, max_position=0.1, max_drawdown=0.2,
                 max_daily_loss=0.05, max_correlation=0.7):
        """
        参数:
            max_position: 单品种最大仓位占比
            max_drawdown: 最大允许回撤
            max_daily_loss: 单日最大亏损
            max_correlation: 持仓间最大相关系数
        """
        self.max_position = max_position
        self.max_drawdown = max_drawdown
        self.max_daily_loss = max_daily_loss
        self.max_correlation = max_correlation

    def check_position_limit(self, current_position, total_capital):
        """检查仓位限制"""
        position_ratio = abs(current_position) / total_capital
        return position_ratio <= self.max_position

    def check_drawdown_limit(self, current_value, peak_value):
        """检查回撤限制"""
        drawdown = (peak_value - current_value) / peak_value
        return drawdown <= self.max_drawdown

    def check_daily_loss_limit(self, daily_pnl, total_capital):
        """检查单日亏损限制"""
        daily_loss_ratio = abs(daily_pnl) / total_capital
        return daily_loss_ratio <= self.max_daily_loss

    def calculate_var(self, returns, confidence=0.95, method='historical'):
        """计算 VaR（详见 6.8 节）"""
        if method == 'historical':
            return np.percentile(returns, (1 - confidence) * 100)
        elif method == 'parametric':
            return returns.mean() - 1.645 * returns.std()
        else:
            raise ValueError(f"未知方法: {method}")
```

### 6.1.4 练习题

**练习 1**：解释为什么量化交易策略在有效市场假说下不应该能够获得超额收益。量化交易者通常如何回应这一批评？

**练习 2**：比较趋势跟踪策略和均值回归策略在以下市场环境中的表现：
- (a) 持续上涨的牛市
- (b) 横盘震荡市场
- (c) 急剧下跌的熊市

**练习 3**：一个完整的量化交易系统包含数据层、信号层、执行层和风控层。请解释为什么风控层应该独立于信号层，而不是将风控规则嵌入到信号生成逻辑中。

**练习 4**：假设你发现了一个在过去10年回测中年化收益率30%、夏普比率2.5的策略。列出至少5个可能导致该策略在实盘中表现远不如回测的原因。

**练习 5**：编写 Python 代码，使用 yfinance 获取任意3只股票过去3年的日线数据，计算它们的日收益率，并绘制价格走势和收益率分布图。

### 6.1.5 练习题参考答案

**练习 1 参考答案**：

在有效市场假说（EMH）下，价格完全反映了所有可得信息，因此任何基于历史数据的策略都无法获得超额收益。具体来说：

- **弱式有效**：技术分析无法获得超额收益（价格已反映所有历史信息）
- **半强式有效**：基本面分析也无法获得超额收益（价格已反映所有公开信息）
- **强式有效**：即使内幕信息也无法获得超额收益

量化交易者的回应：
1. **市场并非完全有效**：市场存在摩擦（交易成本、信息不对称、行为偏差等），导致价格偏离基本面价值
2. **风险补偿**：超额收益可能是对承担特定风险的补偿（如流动性风险、尾部风险）
3. **信息优势**：利用另类数据（卫星图像、社交媒体等）获取传统投资者没有的信息
4. **执行优势**：通过更好的执行算法降低交易成本
5. **行为金融学**：市场参与者存在系统性认知偏差（过度自信、损失厌恶等），导致价格可预测

**练习 2 参考答案**：

(a) **持续上涨的牛市**：
- 趋势跟踪：表现优异。持续上涨产生大量趋势信号，策略能够捕捉大部分涨幅
- 均值回归：表现较差。价格持续偏离"均值"，均值回归策略会过早做空而亏损

(b) **横盘震荡市场**：
- 趋势跟踪：表现较差。频繁产生虚假信号，反复止损
- 均值回归：表现优异。价格在区间内波动，均值回归策略可以反复获利

(c) **急剧下跌的熊市**：
- 趋势跟踪：可能表现良好（如果策略支持做空），但趋势反转时可能来不及退出
- 均值回归：表现很差。价格持续偏离均值，抄底策略会不断亏损

**练习 3 参考答案**：

风控层独立于信号层的原因：

1. **单一职责原则**：信号层负责"该不该交易"，风控层负责"能不能交易"。分离职责使系统更清晰、更易维护。

2. **全局视角**：信号层通常只关注单个策略或单个标的，而风控层需要从全局角度管理风险（总仓位、相关性、集中度等）。

3. **策略无关性**：风控规则应该对所有策略一视同仁。如果将风控嵌入信号层，不同策略的风控标准可能不一致。

4. **可替换性**：独立的风控层可以随时调整风控参数，而不需要修改策略代码。

5. **安全兜底**：即使信号层出现bug或极端情况，独立的风控层仍能保护系统免受灾难性损失。

**练习 4 参考答案**：

可能导致实盘表现远不如回测的原因：

1. **前视偏差（Look-ahead Bias）**：回测中使用了当时不可获得的信息（如使用了未来发布的财务数据）

2. **幸存者偏差（Survivorship Bias）**：回测使用的股票池只包含当前存活的股票，排除了已退市/破产的股票

3. **交易成本低估**：回测中未充分考虑佣金、滑点、冲击成本，尤其是对流动性差的股票

4. **过拟合（Overfitting）**：策略参数是针对历史数据优化的，可能只是拟合了历史噪声而非真实规律

5. **市场制度变化**：涨跌停规则、交易机制、监管政策等发生变化，使得历史规律不再适用

6. **流动性约束**：回测假设可以按任意价格交易，但实盘中大单会显著影响市场价格

7. **数据质量问题**：历史数据可能存在错误、缺失或 survivorship bias

**练习 5 参考答案**：

```python
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 获取3只股票数据
symbols = ['AAPL', 'MSFT', 'GOOGL']
end_date = pd.Timestamp.now()
start_date = end_date - pd.DateOffset(years=3)

data = {}
returns = {}

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

for symbol in symbols:
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'))
    data[symbol] = df['Close']
    returns[symbol] = df['Close'].pct_change().dropna()

# 绘制价格走势（标准化为起始点=100）
prices_df = pd.DataFrame(data)
normalized_prices = prices_df / prices_df.iloc[0] * 100
normalized_prices.plot(ax=axes[0])
axes[0].set_title('标准化价格走势（起始点=100）')
axes[0].set_ylabel('标准化价格')
axes[0].legend(symbols)
axes[0].grid(True, alpha=0.3)

# 绘制收益率分布
returns_df = pd.DataFrame(returns)
for symbol in symbols:
    axes[1].hist(returns_df[symbol], bins=50, alpha=0.5, label=symbol, density=True)
axes[1].set_title('日收益率分布')
axes[1].set_xlabel('日收益率')
axes[1].set_ylabel('密度')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('stock_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# 打印统计摘要
print("\n=== 收益率统计摘要 ===")
print(returns_df.describe().round(4))

# 打印相关系数矩阵
print("\n=== 收益率相关系数矩阵 ===")
print(returns_df.corr().round(4))
```

---

## 6.2 趋势跟踪策略

趋势跟踪是量化交易中最经典、最广泛使用的策略类型之一。其核心逻辑基于**动量效应**——即资产价格在短期内倾向于延续当前趋势。

### 6.2.1 移动平均线交叉策略

#### SMA 交叉原理

**简单移动平均线（Simple Moving Average, SMA）** 是最基础的技术指标之一。$n$ 日 SMA 的定义为：

$$
\text{SMA}(n)_t = \frac{1}{n} \sum_{i=0}^{n-1} P_{t-i}
$$

其中 $P_t$ 为时刻 $t$ 的收盘价。

**双均线交叉策略**使用两条不同周期的均线：

$$
\text{SMA}_{\text{fast}}(n_f)_t = \frac{1}{n_f} \sum_{i=0}^{n_f-1} P_{t-i}
$$

$$
\text{SMA}_{\text{slow}}(n_s)_t = \frac{1}{n_s} \sum_{i=0}^{n_s-1} P_{t-i}
$$

其中 $n_f < n_s$（快速均线周期小于慢速均线周期）。

**交易规则**：
- **金叉（Golden Cross）**：当 $\text{SMA}_{\text{fast}}$ 从下方穿越 $\text{SMA}_{\text{slow}}$ 时，产生**买入信号**
- **死叉（Death Cross）**：当 $\text{SMA}_{\text{fast}}$ 从上方穿越 $\text{SMA}_{\text{slow}}$ 时，产生**卖出信号**

数学表达：

$$
\text{Signal}_t = \begin{cases}
+1 & \text{if } \text{SMA}_{\text{fast},t} > \text{SMA}_{\text{slow},t} \text{ and } \text{SMA}_{\text{fast},t-1} \leq \text{SMA}_{\text{slow},t-1} \\
-1 & \text{if } \text{SMA}_{\text{fast},t} < \text{SMA}_{\text{slow},t} \text{ and } \text{SMA}_{\text{fast},t-1} \geq \text{SMA}_{\text{slow},t-1} \\
0 & \text{otherwise}
\end{cases}
$$

#### 直观解释

快速均线对价格变化更敏感，反应更快；慢速均线更平滑，反应更慢。当快速均线上穿慢速均线时，说明短期价格上涨速度超过了长期平均，暗示趋势向上转变。反之亦然。

可以类比为物理学中的"加速度"概念：
- 快速均线 ≈ 当前速度
- 慢速均线 ≈ 平均速度
- 金叉 ≈ 加速向上（正加速度）
- 死叉 ≈ 加速向下（负加速度）

#### 参数优化（快慢周期选择）

均线周期的选择对策略表现有重大影响。常见的参数组合：

| 策略类型 | 快速周期 | 慢速周期 | 特征 |
|----------|----------|----------|------|
| 短线交易 | 5, 10 | 20, 30 | 信号频繁，交易成本低 |
| 中线交易 | 20, 50 | 100, 200 | 信号适中，适合大多数市场 |
| 长线交易 | 50, 100 | 200, 500 | 信号稀少，适合大趋势 |

**参数优化方法**：

1. **网格搜索（Grid Search）**：遍历所有参数组合
2. **随机搜索（Random Search）**：随机采样参数空间
3. **贝叶斯优化（Bayesian Optimization）**：利用历史评估结果指导搜索

$$
(n_f^*, n_s^*) = \arg\max_{n_f, n_s} \text{Sharpe}(n_f, n_s)
$$

**注意**：参数优化容易导致过拟合。应使用样本外数据验证，或使用交叉验证。

#### Python 完整实现与回测

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from itertools import product

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class SMACrossStrategy:
    """SMA双均线交叉策略"""

    def __init__(self, fast_period=20, slow_period=50):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.name = f"SMA交叉({fast_period},{slow_period})"

    def calculate_signals(self, df):
        """
        计算交易信号

        参数:
            df: DataFrame, 需包含 'Close' 列
        返回:
            DataFrame, 新增 SMA_fast, SMA_slow, position 列
        """
        df = df.copy()

        # 计算均线
        df['SMA_fast'] = df['Close'].rolling(window=self.fast_period).mean()
        df['SMA_slow'] = df['Close'].rolling(window=self.slow_period).mean()

        # 生成持仓信号（1=多头, -1=空头, 0=空仓）
        df['position'] = 0
        df.loc[df['SMA_fast'] > df['SMA_slow'], 'position'] = 1
        df.loc[df['SMA_fast'] < df['SMA_slow'], 'position'] = -1

        # 记录信号变化点
        df['signal_change'] = df['position'].diff()
        df.loc[df['signal_change'] == 2, 'signal_type'] = '金叉买入'
        df.loc[df['signal_change'] == -2, 'signal_type'] = '死叉卖出'
        df.loc[df['signal_change'] == 1, 'signal_type'] = '转为多头'
        df.loc[df['signal_change'] == -1, 'signal_type'] = '转为空头'

        return df

    def backtest(self, df, initial_capital=100000, commission=0.001):
        """
        简单回测

        参数:
            df: 包含 'Close' 列的 DataFrame
            initial_capital: 初始资金
            commission: 佣金费率
        返回:
            dict 包含回测结果
        """
        df = self.calculate_signals(df)
        df = df.dropna()

        # 计算策略收益
        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']

        # 考虑交易成本（仅在换仓时产生）
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission

        # 累计收益
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        # 计算资金曲线
        df['portfolio_value'] = initial_capital * df['cum_returns']
        df['market_value'] = initial_capital * df['cum_market']

        # 统计指标
        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1

        # 年化收益率
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_market = (1 + market_return) ** (1 / n_years) - 1

        # 年化波动率
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        market_vol = df['returns'].std() * np.sqrt(252)

        # 夏普比率（假设无风险利率 3%）
        risk_free_rate = 0.03
        sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0

        # 最大回撤
        cummax = df['cum_returns'].cummax()
        drawdown = (df['cum_returns'] - cummax) / cummax
        max_drawdown = drawdown.min()

        # 胜率
        winning_trades = df[df['strategy_returns'] > 0]
        win_rate = len(winning_trades) / len(df[df['strategy_returns'] != 0]) if len(df[df['strategy_returns'] != 0]) > 0 else 0

        # 交易次数
        total_trades = int(df['trades'].sum())

        results = {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_market': annual_market,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': total_trades,
            'df': df
        }

        return results

    def plot_results(self, results):
        """绘制回测结果"""
        df = results['df']

        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

        # 子图1：价格与均线
        ax1 = axes[0]
        ax1.plot(df.index, df['Close'], label='收盘价', color='black', linewidth=0.8)
        ax1.plot(df.index, df['SMA_fast'], label=f'SMA({self.fast_period})',
                 color='blue', linewidth=0.8, alpha=0.7)
        ax1.plot(df.index, df['SMA_slow'], label=f'SMA({self.slow_period})',
                 color='red', linewidth=0.8, alpha=0.7)

        # 标记买卖信号
        buy_signals = df[df['signal_change'] > 0]
        sell_signals = df[df['signal_change'] < 0]
        ax1.scatter(buy_signals.index, buy_signals['Close'],
                    marker='^', color='green', s=100, label='买入', zorder=5)
        ax1.scatter(sell_signals.index, sell_signals['Close'],
                    marker='v', color='red', s=100, label='卖出', zorder=5)

        ax1.set_title(f'{self.name} - 价格与均线')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # 子图2：资金曲线
        ax2 = axes[1]
        ax2.plot(df.index, df['market_value'], label='买入持有', color='gray',
                 linewidth=0.8)
        ax2.plot(df.index, df['portfolio_value'], label='策略', color='blue',
                 linewidth=0.8)
        ax2.set_title('资金曲线')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylabel('资金')

        # 子图3：回撤
        ax3 = axes[2]
        cummax = df['cum_returns'].cummax()
        drawdown = (df['cum_returns'] - cummax) / cummax * 100
        ax3.fill_between(df.index, drawdown, 0, color='red', alpha=0.3)
        ax3.set_title('回撤')
        ax3.set_ylabel('回撤 (%)')
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


def parameter_optimization(df, fast_range, slow_range, commission=0.001):
    """
    参数网格搜索优化

    参数:
        df: 价格数据
        fast_range: 快速周期范围，如 range(5, 50, 5)
        slow_range: 慢速周期范围，如 range(20, 200, 10)
        commission: 佣金费率
    返回:
        DataFrame 包含所有参数组合的回测结果
    """
    results = []

    for fast, slow in product(fast_range, slow_range):
        if fast >= slow:
            continue  # 快速周期必须小于慢速周期

        strategy = SMACrossStrategy(fast_period=fast, slow_period=slow)
        result = strategy.backtest(df, commission=commission)

        results.append({
            'fast_period': fast,
            'slow_period': slow,
            'total_return': result['total_return'],
            'sharpe_ratio': result['sharpe_ratio'],
            'max_drawdown': result['max_drawdown'],
            'total_trades': result['total_trades']
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('sharpe_ratio', ascending=False)

    return results_df


# ==================== 完整运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    print("正在获取数据...")
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # 默认参数回测
    strategy = SMACrossStrategy(fast_period=20, slow_period=50)
    results = strategy.backtest(df)

    # 打印结果
    print(f"\n{'='*50}")
    print(f"策略: {results['strategy_name']}")
    print(f"{'='*50}")
    print(f"总收益率:     {results['total_return']:.2%}")
    print(f"市场收益率:   {results['market_return']:.2%}")
    print(f"年化收益率:   {results['annual_return']:.2%}")
    print(f"年化波动率:   {results['annual_vol']:.2%}")
    print(f"夏普比率:     {results['sharpe_ratio']:.2f}")
    print(f"最大回撤:     {results['max_drawdown']:.2%}")
    print(f"胜率:         {results['win_rate']:.2%}")
    print(f"交易次数:     {results['total_trades']}")

    # 绘制结果
    fig = strategy.plot_results(results)
    plt.savefig('sma_cross_backtest.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 参数优化
    print("\n正在进行参数优化...")
    opt_results = parameter_optimization(
        df,
        fast_range=range(5, 50, 5),
        slow_range=range(20, 200, 10)
    )
    print("\nTop 10 参数组合（按夏普比率排序）:")
    print(opt_results.head(10).to_string(index=False))
```

### 6.2.2 MACD 策略

#### MACD 计算公式推导

**MACD（Moving Average Convergence Divergence，移动平均收敛散度）** 由 Gerald Appel 于1979年提出，是最流行的技术指标之一。

**计算步骤**：

**第一步：计算 EMA（指数移动平均线）**

EMA 赋予近期数据更大的权重：

$$
\text{EMA}(n)_t = \alpha \cdot P_t + (1 - \alpha) \cdot \text{EMA}(n)_{t-1}
$$

其中平滑因子 $\alpha = \frac{2}{n + 1}$。

展开递推关系：

$$
\text{EMA}(n)_t = \alpha P_t + \alpha(1-\alpha) P_{t-1} + \alpha(1-\alpha)^2 P_{t-2} + \cdots
$$

可以看到，权重以指数方式衰减，越近的数据权重越大。

**第二步：计算 MACD 线（DIF）**

$$
\text{DIF}_t = \text{EMA}(12)_t - \text{EMA}(26)_t
$$

DIF 是短期 EMA 和长期 EMA 的差值，反映了价格短期动量与长期趋势的关系。

**第三步：计算信号线（DEA）**

$$
\text{DEA}_t = \text{EMA}(9)_{\text{DIF},t}
$$

即对 DIF 再做一次 9 日 EMA 平滑。

**第四步：计算 MACD 柱状图（Histogram）**

$$
\text{MACD Histogram}_t = 2 \times (\text{DIF}_t - \text{DEA}_t)
$$

乘以 2 是为了放大差异，便于观察。

#### 信号生成规则

**标准 MACD 交易信号**：

1. **DIF 上穿 DEA（金叉）**：$\text{DIF}_t > \text{DEA}_t$ 且 $\text{DIF}_{t-1} \leq \text{DEA}_{t-1}$ → **买入**
2. **DIF 下穿 DEA（死叉）**：$\text{DIF}_t < \text{DEA}_t$ 且 $\text{DIF}_{t-1} \geq \text{DEA}_{t-1}$ → **卖出**

**增强信号**（结合零轴）：
- DIF 和 DEA 都在零轴上方：多头市场中的买入信号更强
- DIF 和 DEA 都在零轴下方：空头市场中的卖出信号更强
- DIF 从下方穿越零轴：趋势由空转多
- DIF 从上方穿越零轴：趋势由多转空

**背离信号**：
- **看涨背离**：价格创新低，但 MACD 未创新低 → 可能反转上涨
- **看跌背离**：价格创新高，但 MACD 未创新高 → 可能反转下跌

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class MACDStrategy:
    """MACD策略"""

    def __init__(self, fast_period=12, slow_period=26, signal_period=9):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.name = f"MACD({fast_period},{slow_period},{signal_period})"

    def calculate_macd(self, df):
        """
        计算 MACD 指标

        参数:
            df: DataFrame, 需包含 'Close' 列
        返回:
            DataFrame, 新增 EMA_fast, EMA_slow, DIF, DEA, MACD_hist 列
        """
        df = df.copy()

        # 计算 EMA
        df['EMA_fast'] = df['Close'].ewm(
            span=self.fast_period, adjust=False).mean()
        df['EMA_slow'] = df['Close'].ewm(
            span=self.slow_period, adjust=False).mean()

        # 计算 DIF（MACD线）
        df['DIF'] = df['EMA_fast'] - df['EMA_slow']

        # 计算 DEA（信号线）
        df['DEA'] = df['DIF'].ewm(
            span=self.signal_period, adjust=False).mean()

        # 计算 MACD 柱状图
        df['MACD_hist'] = 2 * (df['DIF'] - df['DEA'])

        return df

    def generate_signals(self, df, use_zero_line=False):
        """
        生成交易信号

        参数:
            df: 包含 'Close' 列的 DataFrame
            use_zero_line: 是否使用零轴过滤
        返回:
            DataFrame, 新增 position, signal_type 列
        """
        df = self.calculate_macd(df)

        # 基本信号
        df['position'] = 0
        df.loc[df['DIF'] > df['DEA'], 'position'] = 1
        df.loc[df['DIF'] < df['DEA'], 'position'] = -1

        # 零轴过滤
        if use_zero_line:
            df.loc[(df['DIF'] < 0) & (df['DEA'] < 0), 'position'] = -1

        # 信号变化
        df['signal_change'] = df['position'].diff()

        return df

    def backtest(self, df, initial_capital=100000, commission=0.001,
                 use_zero_line=False):
        """回测"""
        df = self.generate_signals(df, use_zero_line=use_zero_line)
        df = df.dropna()

        # 计算收益
        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']

        # 交易成本
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission

        # 累计收益
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        # 资金曲线
        df['portfolio_value'] = initial_capital * df['cum_returns']
        df['market_value'] = initial_capital * df['cum_market']

        # 统计指标
        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0

        cummax = df['cum_returns'].cummax()
        max_drawdown = ((df['cum_returns'] - cummax) / cummax).min()

        return {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'df': df
        }

    def plot_macd(self, df):
        """绘制 MACD 图"""
        df = self.calculate_macd(df)

        fig, axes = plt.subplots(3, 1, figsize=(14, 10),
                                  gridspec_kw={'height_ratios': [3, 1, 1]},
                                  sharex=True)

        # 价格
        axes[0].plot(df.index, df['Close'], label='收盘价', color='black')
        axes[0].plot(df.index, df['EMA_fast'], label=f'EMA({self.fast_period})',
                      color='blue', alpha=0.7)
        axes[0].plot(df.index, df['EMA_slow'], label=f'EMA({self.slow_period})',
                      color='red', alpha=0.7)
        axes[0].set_title(f'{self.name}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # DIF 和 DEA
        axes[1].plot(df.index, df['DIF'], label='DIF', color='blue')
        axes[1].plot(df.index, df['DEA'], label='DEA', color='orange')
        axes[1].axhline(y=0, color='black', linewidth=0.5)
        axes[1].set_title('DIF 与 DEA')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # MACD 柱状图
        colors = ['red' if v < 0 else 'green' for v in df['MACD_hist']]
        axes[2].bar(df.index, df['MACD_hist'], color=colors, width=0.8)
        axes[2].axhline(y=0, color='black', linewidth=0.5)
        axes[2].set_title('MACD 柱状图')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # MACD 分析
    strategy = MACDStrategy(fast_period=12, slow_period=26, signal_period=9)

    # 回测
    results = strategy.backtest(df)
    print(f"\n{'='*50}")
    print(f"策略: {results['strategy_name']}")
    print(f"{'='*50}")
    print(f"总收益率:   {results['total_return']:.2%}")
    print(f"夏普比率:   {results['sharpe_ratio']:.2f}")
    print(f"最大回撤:   {results['max_drawdown']:.2%}")

    # 绘制 MACD 图
    fig = strategy.plot_macd(df)
    plt.savefig('macd_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.2.3 布林带突破策略

#### 布林带计算

**布林带（Bollinger Bands）** 由 John Bollinger 于1980年代提出，由三条线组成：

$$
\text{中轨（Middle Band）} = \text{SMA}(n)_t = \frac{1}{n} \sum_{i=0}^{n-1} P_{t-i}
$$

$$
\text{上轨（Upper Band）} = \text{SMA}(n)_t + k \cdot \sigma_t
$$

$$
\text{下轨（Lower Band）} = \text{SMA}(n)_t - k \cdot \sigma_t
$$

其中 $\sigma_t$ 为过去 $n$ 日的标准差：

$$
\sigma_t = \sqrt{\frac{1}{n} \sum_{i=0}^{n-1} (P_{t-i} - \text{SMA}(n)_t)^2}
$$

参数 $k$ 通常取 2（即约 95% 置信区间），$n$ 通常取 20。

#### 突破与回归信号

布林带可以产生两种截然不同的信号：

**1. 突破信号（趋势跟踪）**：
- 价格突破上轨 → 做多（趋势加速向上）
- 价格突破下轨 → 做空（趋势加速向下）

**2. 回归信号（均值回归）**：
- 价格触及上轨 → 做空（价格过高，将回归）
- 价格触及下轨 → 做多（价格过低，将回归）

**布林带宽度（Bandwidth）** 可以衡量市场波动性：

$$
\text{BW}_t = \frac{\text{Upper}_t - \text{Lower}_t}{\text{Middle}_t}
$$

布林带收窄（Squeeze）通常预示着即将出现大幅波动。

**%B 指标**：

$$
\%B_t = \frac{P_t - \text{Lower}_t}{\text{Upper}_t - \text{Lower}_t}
$$

- $\%B > 1$：价格在上轨之上
- $\%B < 0$：价格在下轨之下
- $\%B = 0.5$：价格在中轨处

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class BollingerBandsStrategy:
    """布林带策略"""

    def __init__(self, period=20, num_std=2.0, mode='breakout'):
        """
        参数:
            period: 均线周期
            num_std: 标准差倍数
            mode: 'breakout'=突破策略, 'reversion'=回归策略
        """
        self.period = period
        self.num_std = num_std
        self.mode = mode
        self.name = f"布林带{'突破' if mode == 'breakout' else '回归'}({period},{num_std})"

    def calculate_bands(self, df):
        """计算布林带"""
        df = df.copy()
        df['BB_middle'] = df['Close'].rolling(window=self.period).mean()
        rolling_std = df['Close'].rolling(window=self.period).std()
        df['BB_upper'] = df['BB_middle'] + self.num_std * rolling_std
        df['BB_lower'] = df['BB_middle'] - self.num_std * rolling_std
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
        df['BB_pctB'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
        return df

    def generate_signals(self, df):
        """生成交易信号"""
        df = self.calculate_bands(df)
        df = df.dropna()

        df['position'] = 0

        if self.mode == 'breakout':
            # 突破策略：价格突破上轨做多，突破下轨做空
            df.loc[df['Close'] > df['BB_upper'], 'position'] = 1
            df.loc[df['Close'] < df['BB_lower'], 'position'] = -1
        elif self.mode == 'reversion':
            # 回归策略：价格触及上轨做空，触及下轨做多
            df.loc[df['BB_pctB'] > 1.0, 'position'] = -1
            df.loc[df['BB_pctB'] < 0.0, 'position'] = 1

        return df

    def backtest(self, df, initial_capital=100000, commission=0.001):
        """回测"""
        df = self.generate_signals(df)

        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0
        cummax = df['cum_returns'].cummax()
        max_drawdown = ((df['cum_returns'] - cummax) / cummax).min()

        return {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'df': df
        }

    def plot_bands(self, df):
        """绘制布林带"""
        df = self.calculate_bands(df)
        df = df.dropna()

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1]})

        # 布林带
        ax1 = axes[0]
        ax1.plot(df.index, df['Close'], label='收盘价', color='black',
                 linewidth=0.8)
        ax1.plot(df.index, df['BB_middle'], label=f'中轨 SMA({self.period})',
                 color='blue', linewidth=0.8)
        ax1.fill_between(df.index, df['BB_upper'], df['BB_lower'],
                         alpha=0.1, color='blue', label='布林带')
        ax1.set_title(f'{self.name}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # %B
        ax2 = axes[1]
        ax2.plot(df.index, df['BB_pctB'], color='purple', linewidth=0.8)
        ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=0.5)
        ax2.axhline(y=0.0, color='green', linestyle='--', linewidth=0.5)
        ax2.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5)
        ax2.fill_between(df.index, df['BB_pctB'], 0, where=df['BB_pctB'] > 1,
                          alpha=0.3, color='red')
        ax2.fill_between(df.index, df['BB_pctB'], 0, where=df['BB_pctB'] < 0,
                          alpha=0.3, color='green')
        ax2.set_title('%B 指标')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # 突破策略
    strategy_breakout = BollingerBandsStrategy(period=20, num_std=2.0, mode='breakout')
    results_breakout = strategy_breakout.backtest(df)

    # 回归策略
    strategy_reversion = BollingerBandsStrategy(period=20, num_std=2.0, mode='reversion')
    results_reversion = strategy_reversion.backtest(df)

    print(f"布林带突破: 收益率={results_breakout['total_return']:.2%}, "
          f"夏普={results_breakout['sharpe_ratio']:.2f}")
    print(f"布林带回归: 收益率={results_reversion['total_return']:.2%}, "
          f"夏普={results_reversion['sharpe_ratio']:.2f}")

    fig = strategy_breakout.plot_bands(df)
    plt.savefig('bollinger_bands.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.2.4 通道突破策略（Donchian Channel）

#### 海龟交易法则

**唐奇安通道（Donchian Channel）** 由 Richard Donchian 发明，后来被著名的**海龟交易法则（Turtle Trading Rules）** 采用。

**通道计算**：

$$
\text{上轨}_t = \max(P_{t-n}, P_{t-n+1}, \ldots, P_t)
$$

$$
\text{下轨}_t = \min(P_{t-n}, P_{t-n+1}, \ldots, P_t)
$$

其中 $n$ 通常取 20（即过去20日的最高价和最低价）。

**海龟交易法则的核心规则**：

1. **入场**：
   - 做多：价格突破 $n_1$ 日最高价（$n_1 = 20$）
   - 做空：价格突破 $n_1$ 日最低价

2. **出场**：
   - 多头平仓：价格跌破 $n_2$ 日最低价（$n_2 = 10$）
   - 空头平仓：价格突破 $n_2$ 日最高价

3. **仓位管理**：
   - 使用 **ATR（Average True Range）** 计算头寸规模
   - 每个头寸的风险不超过账户的 2%

$$
\text{头寸规模} = \frac{\text{账户价值} \times 2\%}{\text{ATR}}
$$

4. **加仓规则**：
   - 每上涨 $1/2 \times \text{ATR}$ 加仓一次
   - 最多加仓 4 次

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class DonchianChannelStrategy:
    """唐奇安通道突破策略（海龟交易法则）"""

    def __init__(self, entry_period=20, exit_period=10, risk_per_trade=0.02):
        """
        参数:
            entry_period: 入场通道周期
            exit_period: 出场通道周期
            risk_per_trade: 每笔交易风险比例
        """
        self.entry_period = entry_period
        self.exit_period = exit_period
        self.risk_per_trade = risk_per_trade
        self.name = f"海龟法则({entry_period},{exit_period})"

    def calculate_atr(self, df, period=20):
        """计算 ATR（真实波动幅度均值）"""
        df = df.copy()
        df['TR'] = np.maximum(
            df['High'] - df['Low'],
            np.maximum(
                abs(df['High'] - df['Close'].shift(1)),
                abs(df['Low'] - df['Close'].shift(1))
            )
        )
        df['ATR'] = df['TR'].rolling(window=period).mean()
        return df

    def calculate_channel(self, df):
        """计算唐奇安通道"""
        df = df.copy()
        df['DC_upper_entry'] = df['High'].rolling(window=self.entry_period).max()
        df['DC_lower_entry'] = df['Low'].rolling(window=self.entry_period).min()
        df['DC_upper_exit'] = df['High'].rolling(window=self.exit_period).max()
        df['DC_lower_exit'] = df['Low'].rolling(window=self.exit_period).min()
        return df

    def generate_signals(self, df):
        """生成交易信号"""
        df = self.calculate_channel(df)
        df = self.calculate_atr(df)
        df = df.dropna()

        df['position'] = 0

        # 入场信号
        long_entry = df['Close'] > df['DC_upper_entry'].shift(1)
        short_entry = df['Close'] < df['DC_lower_entry'].shift(1)

        # 出场信号
        long_exit = df['Close'] < df['DC_lower_exit'].shift(1)
        short_exit = df['Close'] > df['DC_upper_exit'].shift(1)

        # 生成持仓
        position = 0
        positions = []

        for i in range(len(df)):
            if position == 0:  # 空仓
                if long_entry.iloc[i]:
                    position = 1
                elif short_entry.iloc[i]:
                    position = -1
            elif position == 1:  # 持多
                if long_exit.iloc[i]:
                    position = 0
            elif position == -1:  # 持空
                if short_exit.iloc[i]:
                    position = 0
            positions.append(position)

        df['position'] = positions
        return df

    def backtest(self, df, initial_capital=100000, commission=0.001):
        """回测"""
        df = self.generate_signals(df)

        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0
        cummax = df['cum_returns'].cummax()
        max_drawdown = ((df['cum_returns'] - cummax) / cummax).min()

        return {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'df': df
        }

    def plot_channel(self, df):
        """绘制唐奇安通道"""
        df = self.calculate_channel(df)
        df = df.dropna()

        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(df.index, df['Close'], label='收盘价', color='black',
                linewidth=0.8)
        ax.plot(df.index, df['DC_upper_entry'], label=f'入场上轨({self.entry_period})',
                color='green', linewidth=0.8, linestyle='--')
        ax.plot(df.index, df['DC_lower_entry'], label=f'入场下轨({self.entry_period})',
                color='red', linewidth=0.8, linestyle='--')
        ax.fill_between(df.index, df['DC_upper_entry'], df['DC_lower_entry'],
                         alpha=0.1, color='blue')

        ax.set_title(f'{self.name} - 唐奇安通道')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    strategy = DonchianChannelStrategy(entry_period=20, exit_period=10)
    results = strategy.backtest(df)

    print(f"\n{'='*50}")
    print(f"策略: {results['strategy_name']}")
    print(f"{'='*50}")
    print(f"总收益率:   {results['total_return']:.2%}")
    print(f"年化收益率: {results['annual_return']:.2%}")
    print(f"夏普比率:   {results['sharpe_ratio']:.2f}")
    print(f"最大回撤:   {results['max_drawdown']:.2%}")

    fig = strategy.plot_channel(df)
    plt.savefig('donchian_channel.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.2.5 趋势策略的优缺点分析

#### 优点

1. **大趋势获利丰厚**：趋势跟踪策略在强趋势市场中能获得极高的盈亏比，一笔成功的交易可以弥补多笔小亏损
2. **规则明确**：交易规则清晰、客观，不依赖主观判断
3. **无需预测**：不需要预测趋势何时开始或结束，只需跟随
4. **适合系统化**：天然适合程序化交易
5. **风险可控**：通过止损可以控制每笔交易的最大亏损

#### 缺点

1. **震荡市中亏损**：在横盘震荡市场中频繁产生虚假信号，反复止损
2. **胜率低**：通常只有 30%-50% 的交易是盈利的，需要强大的心理承受能力
3. **滞后性**：移动平均线等指标具有滞后性，入场和出场通常晚于趋势的实际转折点
4. **回撤大**：趋势跟踪策略的最大回撤可能很大（20%-50%）
5. **参数敏感**：策略表现对参数选择敏感，不同市场环境需要不同参数

#### 改进方向

1. **趋势过滤器**：使用 ADX、市场状态识别等工具判断是否存在趋势，只在趋势市场中启用策略
2. **多时间框架**：结合不同时间周期的信号进行确认
3. **自适应参数**：根据市场波动率动态调整参数
4. **多策略组合**：与均值回归策略组合，在不同市场环境中自动切换

### 6.2.6 练习题

**练习 1**：证明 EMA 的权重之和为 1，并计算 EMA(12) 中最近 3 天数据的权重占比。

**练习 2**：编写 Python 代码，对 SMA 交叉策略进行参数优化，使用 walk-forward（滚动窗口）方法避免过拟合。具体要求：
- 训练窗口：2年
- 测试窗口：1年
- 滚动步长：1年
- 快速周期范围：5-50
- 慢速周期范围：20-200

**练习 3**：推导 MACD 柱状图与价格加速度的关系，解释为什么 MACD 柱状图可以用于判断趋势强度。

**练习 4**：实现一个自适应布林带策略，其中标准差倍数 $k$ 根据市场波动率动态调整：当波动率高时 $k$ 增大，波动率低时 $k$ 减小。

**练习 5**：比较 SMA 交叉、MACD、布林带突破和唐奇安通道四种趋势策略在以下方面的差异：
- (a) 信号滞后程度
- (b) 对参数的敏感性
- (c) 在不同市场环境中的适应性

### 6.2.7 练习题参考答案

**练习 1 参考答案**：

EMA 权重之和：

$$
\sum_{i=0}^{\infty} w_i = \sum_{i=0}^{\infty} \alpha(1-\alpha)^i = \alpha \cdot \frac{1}{1-(1-\alpha)} = \alpha \cdot \frac{1}{\alpha} = 1
$$

其中使用了等比数列求和公式 $\sum_{i=0}^{\infty} r^i = \frac{1}{1-r}$（当 $|r| < 1$ 时）。

对于 EMA(12)，$\alpha = \frac{2}{12+1} = \frac{2}{13} \approx 0.1538$。

最近 3 天的权重：
- 今天：$\alpha = 0.1538$
- 昨天：$\alpha(1-\alpha) = 0.1538 \times 0.8462 = 0.1302$
- 前天：$\alpha(1-\alpha)^2 = 0.1538 \times 0.8462^2 = 0.1102$

最近 3 天权重占比 = $0.1538 + 0.1302 + 0.1102 = 0.3942$，即约 39.4%。

```python
# Python 验证
alpha = 2 / 13
weights = [alpha * (1 - alpha)**i for i in range(3)]
print(f"最近3天权重: {[f'{w:.4f}' for w in weights]}")
print(f"权重之和: {sum(weights):.4f}")
print(f"占比: {sum(weights)*100:.2f}%")
```

**练习 2 参考答案**：

```python
import numpy as np
import pandas as pd
import yfinance as yf
from itertools import product

def walk_forward_optimization(symbol, train_years=2, test_years=1,
                                fast_range=range(5, 55, 5),
                                slow_range=range(20, 205, 10)):
    """
    Walk-Forward 参数优化

    在每个训练窗口中寻找最优参数，然后在测试窗口中使用该参数
    """
    # 获取数据
    ticker = yf.Ticker(symbol)
    df = ticker.history(start='2015-01-01', end='2024-12-31')

    train_days = train_years * 252
    test_days = test_years * 252
    step_days = test_years * 252

    all_test_results = []

    # 滚动窗口
    start_idx = 0
    while start_idx + train_days + test_days <= len(df):
        # 训练集
        train_df = df.iloc[start_idx:start_idx + train_days]
        # 测试集
        test_df = df.iloc[start_idx + train_days:start_idx + train_days + test_days]

        print(f"\n训练期: {train_df.index[0].date()} ~ {train_df.index[-1].date()}")
        print(f"测试期: {test_df.index[0].date()} ~ {test_df.index[-1].date()}")

        # 在训练集上优化参数
        best_sharpe = -np.inf
        best_params = None

        for fast, slow in product(fast_range, slow_range):
            if fast >= slow:
                continue

            strategy = SMACrossStrategy(fast_period=fast, slow_period=slow)
            result = strategy.backtest(train_df)

            if result['sharpe_ratio'] > best_sharpe:
                best_sharpe = result['sharpe_ratio']
                best_params = (fast, slow)

        print(f"最优参数: fast={best_params[0]}, slow={best_params[1]}, "
              f"训练夏普={best_sharpe:.2f}")

        # 在测试集上使用最优参数
        strategy = SMACrossStrategy(fast_period=best_params[0],
                                     slow_period=best_params[1])
        test_result = strategy.backtest(test_df)

        print(f"测试结果: 收益率={test_result['total_return']:.2%}, "
              f"夏普={test_result['sharpe_ratio']:.2f}")

        all_test_results.append({
            'test_start': test_df.index[0],
            'test_end': test_df.index[-1],
            'fast': best_params[0],
            'slow': best_params[1],
            'train_sharpe': best_sharpe,
            'test_return': test_result['total_return'],
            'test_sharpe': test_result['sharpe_ratio'],
            'test_drawdown': test_result['max_drawdown']
        })

        start_idx += step_days

    # 汇总结果
    results_df = pd.DataFrame(all_test_results)
    print(f"\n{'='*60}")
    print("Walk-Forward 测试结果汇总")
    print(f"{'='*60}")
    print(f"平均测试收益率: {results_df['test_return'].mean():.2%}")
    print(f"平均测试夏普:   {results_df['test_sharpe'].mean():.2f}")
    print(f"平均最大回撤:   {results_df['test_drawdown'].mean():.2%}")
    print(f"测试夏普>0的比例: {(results_df['test_sharpe'] > 0).mean():.2%}")

    return results_df

# 运行
results = walk_forward_optimization('AAPL')
```

**练习 3 参考答案**：

MACD 柱状图与价格加速度的关系：

DIF 是短期 EMA 与长期 EMA 的差值：

$$
\text{DIF}_t = \text{EMA}(12)_t - \text{EMA}(26)_t
$$

对 DIF 求差分（离散时间导数）：

$$
\Delta \text{DIF}_t = \text{DIF}_t - \text{DIF}_{t-1}
$$

$$
= [\text{EMA}(12)_t - \text{EMA}(26)_t] - [\text{EMA}(12)_{t-1} - \text{EMA}(26)_{t-1}]
$$

$$
= \Delta \text{EMA}(12)_t - \Delta \text{EMA}(26)_t
$$

由于 EMA(12) 对价格变化更敏感，$\Delta \text{EMA}(12)$ 近似于价格的"短期速度"，而 $\Delta \text{EMA}(26)$ 近似于价格的"长期速度"。因此：

$$
\Delta \text{DIF} \approx \text{短期速度} - \text{长期速度} \approx \text{加速度}
$$

MACD 柱状图 = $2 \times (\text{DIF} - \text{DEA})$，而 DEA 是 DIF 的 EMA 平滑，所以：

$$
\text{MACD Histogram} \propto \text{DIF} - \text{EMA}(\text{DIF}) \approx \Delta \text{DIF}
$$

因此，MACD 柱状图近似于价格的**二阶导数（加速度）**：
- 柱状图 > 0 且增大：价格上涨加速
- 柱状图 > 0 但减小：价格上涨减速
- 柱状图 < 0 且减小：价格下跌加速
- 柱状图 < 0 但增大：价格下跌减速

**练习 4 参考答案**：

```python
class AdaptiveBollingerBands:
    """自适应布林带策略"""

    def __init__(self, period=20, base_std=2.0, vol_lookback=60):
        self.period = period
        self.base_std = base_std
        self.vol_lookback = vol_lookback

    def calculate(self, df):
        df = df.copy()
        df['BB_middle'] = df['Close'].rolling(window=self.period).mean()
        rolling_std = df['Close'].rolling(window=self.period).std()

        # 计算历史波动率百分位
        hist_vol = df['Close'].pct_change().rolling(window=self.vol_lookback).std()
        df['vol_percentile'] = hist_vol.rank(pct=True)

        # 动态调整 k：波动率越高，k 越大
        # 波动率百分位 0-1 映射到 k: 1.5-3.0
        df['k'] = 1.5 + 1.5 * df['vol_percentile']

        df['BB_upper'] = df['BB_middle'] + df['k'] * rolling_std
        df['BB_lower'] = df['BB_middle'] - df['k'] * rolling_std

        return df
```

**练习 5 参考答案**：

| 维度 | SMA交叉 | MACD | 布林带突破 | 唐奇安通道 |
|------|---------|------|------------|------------|
| 信号滞后程度 | 高（双均线都有滞后） | 中（EMA比SMA响应快） | 低（基于价格突破） | 低（基于价格突破） |
| 参数敏感性 | 高（两个周期参数） | 中（三个周期参数，但默认值较稳健） | 中（周期+标准差倍数） | 中（入场+出场周期） |
| 趋势市场 | 良好 | 良好 | 良好 | 优秀 |
| 震荡市场 | 差 | 一般 | 一般 | 差 |
| 波动率适应性 | 差 | 一般 | 好（带宽自适应） | 差 |

---

## 6.3 均值回归策略

均值回归策略基于一个核心假设：**价格偏离其均衡水平后，存在一种将其拉回均衡的力量**。这与趋势跟踪策略的假设恰好相反。

### 6.3.1 均值回归的数学基础

#### 平稳性检验（ADF 检验）

均值回归策略有效的前提是价格序列是**平稳的（Stationary）** 或存在**均值回归特性**。

**平稳性的定义**：

一个时间序列 $\{X_t\}$ 是**弱平稳（Covariance Stationary）** 的，如果满足：
1. $E[X_t] = \mu$（常数，不随时间变化）
2. $\text{Var}(X_t) = \sigma^2$（常数）
3. $\text{Cov}(X_t, X_{t+h}) = \gamma(h)$（只依赖于滞后阶数 $h$）

**ADF 检验（Augmented Dickey-Fuller Test）**：

ADF 检验是检验时间序列是否存在单位根的标准方法。

原假设 $H_0$：序列存在单位根（非平稳）

ADF 回归模型：

$$
\Delta X_t = \alpha + \beta t + \gamma X_{t-1} + \sum_{i=1}^{p} \delta_i \Delta X_{t-i} + \epsilon_t
$$

其中：
- $\Delta X_t = X_t - X_{t-1}$
- $\alpha$ 为常数项
- $\beta t$ 为趋势项
- $\gamma$ 为关键参数
- $p$ 为滞后阶数

检验统计量：

$$
\text{ADF} = \frac{\hat{\gamma}}{\text{SE}(\hat{\gamma})}
$$

**判断规则**：
- 如果 ADF 统计量 < 临界值 → 拒绝 $H_0$，序列是平稳的（存在均值回归）
- 如果 ADF 统计量 > 临界值 → 不能拒绝 $H_0$，序列是非平稳的

**p 值解释**：
- p < 0.01：极强的证据表明序列平稳
- p < 0.05：较强的证据表明序列平稳
- p < 0.10：较弱的证据表明序列平稳
- p > 0.10：没有足够证据拒绝非平稳假设

#### 半衰期计算（OU 过程）

**Ornstein-Uhlenbeck 过程** 是描述均值回归的经典随机过程：

$$
dX_t = \theta(\mu - X_t)dt + \sigma dW_t
$$

其中：
- $\theta > 0$：均值回归速度
- $\mu$：长期均值
- $\sigma$：波动率
- $W_t$：标准布朗运动

**离散化形式**（用于参数估计）：

$$
X_{t+1} - X_t = \theta(\mu - X_t)\Delta t + \sigma \sqrt{\Delta t} \cdot Z_t
$$

其中 $Z_t \sim N(0,1)$。

整理得：

$$
X_{t+1} = (1 - \theta \Delta t) X_t + \theta \mu \Delta t + \sigma \sqrt{\Delta t} \cdot Z_t
$$

令 $\phi = 1 - \theta \Delta t$，$c = \theta \mu \Delta t$，则：

$$
X_{t+1} = \phi X_t + c + \epsilon_t
$$

这等价于一个 AR(1) 过程。通过 OLS 回归可以估计 $\phi$ 和 $c$。

**半衰期（Half-Life）** 是衡量均值回归速度的关键指标：

$$
\text{Half-Life} = \frac{\ln(2)}{\theta} = \frac{-\ln(2)}{\ln(\phi)} \cdot \Delta t
$$

其中 $\phi$ 是 AR(1) 回归的系数。

**半衰期的直观含义**：
- 半衰期 = 偏离均值减半所需的时间
- 半衰期越短 → 均值回归越快 → 适合均值回归策略
- 半衰期越长 → 均值回归越慢 → 不适合均值回归策略
- 一般认为半衰期在 5-50 个交易日之间适合均值回归策略

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class MeanReversionAnalyzer:
    """均值回归分析工具"""

    @staticmethod
    def adf_test(series, title=""):
        """
        ADF 平稳性检验

        参数:
            series: pd.Series, 待检验的时间序列
            title: str, 序列名称
        返回:
            dict 包含检验结果
        """
        result = adfuller(series.dropna(), autolag='AIC')

        output = {
            'title': title,
            'adf_statistic': result[0],
            'p_value': result[1],
            'used_lag': result[2],
            'n_obs': result[3],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }

        print(f"\n{'='*50}")
        print(f"ADF 检验: {title}")
        print(f"{'='*50}")
        print(f"ADF 统计量:     {result[0]:.4f}")
        print(f"p 值:           {result[1]:.4f}")
        print(f"使用滞后阶数:   {result[2]}")
        print(f"观测值数量:     {result[3]}")
        print(f"临界值:")
        for key, value in result[4].items():
            print(f"  {key}: {value:.4f}")
        print(f"结论: {'平稳（存在均值回归）' if result[1] < 0.05 else '非平稳（不存在均值回归）'}")

        return output

    @staticmethod
    def calculate_half_life(series):
        """
        计算均值回归半衰期

        基于 OU 过程的离散化 AR(1) 模型

        参数:
            series: pd.Series, 价格序列
        返回:
            float, 半衰期（以数据频率为单位）
        """
        # 计算滞后差分
        y = series.diff().dropna()
        x = series.shift(1).dropna()

        # 对齐
        y = y.loc[x.index]

        # OLS 回归: y = phi * x + c
        X = add_constant(x)
        model = OLS(y, X).fit()

        phi = model.params.iloc[1]  # AR(1) 系数

        if phi >= 1:
            return np.inf  # 不存在均值回归

        # 计算半衰期
        half_life = -np.log(2) / np.log(phi)

        print(f"\n半衰期计算结果:")
        print(f"  AR(1) 系数 (phi): {phi:.4f}")
        print(f"  半衰期: {half_life:.2f} 个周期")
        print(f"  解释: {'适合均值回归策略' if 5 <= half_life <= 50 else '不适合均值回归策略'}")

        return half_life

    @staticmethod
    def hurst_exponent(series, max_lag=100):
        """
        计算 Hurst 指数

        Hurst 指数用于判断时间序列的特征:
        - H < 0.5: 均值回归
        - H = 0.5: 随机游走
        - H > 0.5: 趋势跟踪

        参数:
            series: pd.Series
            max_lag: 最大滞后阶数
        返回:
            float, Hurst 指数
        """
        series = series.dropna().values
        n = len(series)
        lags = range(2, min(max_lag, n // 2))

        # 计算重标极差 (R/S)
        rs_values = []

        for lag in lags:
            # 将序列分成若干子区间
            n_intervals = n // lag
            if n_intervals < 1:
                continue

            rs_list = []
            for i in range(n_intervals):
                segment = series[i * lag:(i + 1) * lag]
                if len(segment) < 2:
                    continue

                mean = np.mean(segment)
                deviations = segment - mean
                cumulative = np.cumsum(deviations)
                R = np.max(cumulative) - np.min(cumulative)
                S = np.std(segment)

                if S > 0:
                    rs_list.append(R / S)

            if rs_list:
                rs_values.append((lag, np.mean(rs_list)))

        if not rs_values:
            return 0.5

        # 对 log(R/S) vs log(lag) 做线性回归
        lags_arr = np.array([x[0] for x in rs_values])
        rs_arr = np.array([x[1] for x in rs_values])

        log_lags = np.log(lags_arr)
        log_rs = np.log(rs_arr)

        # OLS 回归
        X = add_constant(log_lags)
        model = OLS(log_rs, X).fit()
        hurst = model.params.iloc[1]

        print(f"\nHurst 指数: {hurst:.4f}")
        if hurst < 0.4:
            print("  结论: 强均值回归特征")
        elif hurst < 0.5:
            print("  结论: 弱均值回归特征")
        elif hurst < 0.6:
            print("  结论: 接近随机游走")
        else:
            print("  结论: 趋势跟踪特征")

        return hurst


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    analyzer = MeanReversionAnalyzer()

    # 对价格序列做 ADF 检验
    analyzer.adf_test(df['Close'], "AAPL 收盘价")

    # 对收益率做 ADF 检验
    returns = df['Close'].pct_change()
    analyzer.adf_test(returns, "AAPL 日收益率")

    # 计算半衰期
    half_life = analyzer.calculate_half_life(df['Close'])

    # 计算 Hurst 指数
    hurst = analyzer.hurst_exponent(df['Close'])

    # 对不同股票进行分析
    symbols = ['AAPL', 'MSFT', 'GLD', 'USO']
    print("\n\n" + "=" * 60)
    print("多股票均值回归特征对比")
    print("=" * 60)

    for symbol in symbols:
        t = yf.Ticker(symbol)
        data = t.history(start='2020-01-01', end='2024-12-31')
        if len(data) > 100:
            hl = analyzer.calculate_half_life(data['Close'])
            h = analyzer.hurst_exponent(data['Close'])
            print(f"\n{symbol}: 半衰期={hl:.1f}天, Hurst={h:.4f}")
```

### 6.3.2 RSI 策略

#### RSI 公式推导

**RSI（Relative Strength Index，相对强弱指数）** 由 J. Welles Wilder 于1978年提出。

**计算步骤**：

**第一步：计算价格变动**

$$
\Delta P_t = P_t - P_{t-1}
$$

**第二步：分离涨跌**

$$
U_t = \max(\Delta P_t, 0), \quad D_t = \max(-\Delta P_t, 0)
$$

**第三步：计算平均涨跌幅**

Wilder 使用的是**指数移动平均（EMA/SMMA）**：

$$
\overline{U}_t = \frac{1}{n} \sum_{i=0}^{n-1} U_{t-i} \quad \text{(第一个 n 日)}
$$

$$
\overline{U}_t = \frac{\overline{U}_{t-1} \times (n-1) + U_t}{n} \quad \text{(后续)}
$$

同理计算 $\overline{D}_t$。

**第四步：计算 RS 和 RSI**

$$
\text{RS}_t = \frac{\overline{U}_t}{\overline{D}_t}
$$

$$
\text{RSI}_t = 100 - \frac{100}{1 + \text{RS}_t} = 100 \times \frac{\overline{U}_t}{\overline{U}_t + \overline{D}_t}
$$

**RSI 的取值范围**：$0 \leq \text{RSI} \leq 100$

**数学性质**：
- RSI = 50 时，平均涨幅等于平均跌幅（中性）
- RSI > 50 时，平均涨幅大于平均跌幅（偏多）
- RSI < 50 时，平均涨幅小于平均跌幅（偏空）

#### 超买超卖信号

**标准阈值**：
- RSI > 70：**超买（Overbought）**，价格可能过高
- RSI < 30：**超卖（Oversold）**，价格可能过低

**交易规则**（均值回归模式）：
- RSI 从上方穿越 70 → **卖出信号**
- RSI 从下方穿越 30 → **买入信号**

**注意**：在强趋势中，RSI 可以长时间停留在超买/超卖区域。因此，RSI 信号在震荡市场中更有效。

**RSI 背离**：
- **看涨背离**：价格创新低，RSI 未创新低 → 下跌动能减弱
- **看跌背离**：价格创新高，RSI 未创新高 → 上涨动能减弱

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class RSIStrategy:
    """RSI 均值回归策略"""

    def __init__(self, period=14, overbought=70, oversold=30):
        self.period = period
        self.overbought = overbought
        self.oversold = oversold
        self.name = f"RSI均值回归({period},{oversold},{overbought})"

    def calculate_rsi(self, df):
        """计算 RSI"""
        df = df.copy()
        delta = df['Close'].diff()

        # 分离涨跌
        gain = delta.copy()
        loss = delta.copy()
        gain[gain < 0] = 0
        loss[loss > 0] = 0
        loss = -loss

        # 使用 EMA（Wilder 方法）
        avg_gain = gain.ewm(alpha=1/self.period, min_periods=self.period).mean()
        avg_loss = loss.ewm(alpha=1/self.period, min_periods=self.period).mean()

        # 计算 RS 和 RSI
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))

        return df

    def generate_signals(self, df):
        """生成交易信号"""
        df = self.calculate_rsi(df)
        df = df.dropna()

        df['position'] = 0

        # RSI 超卖 -> 买入
        df.loc[df['RSI'] < self.oversold, 'position'] = 1
        # RSI 超买 -> 卖出
        df.loc[df['RSI'] > self.overbought, 'position'] = -1

        # 信号变化
        df['signal_change'] = df['position'].diff()

        return df

    def backtest(self, df, initial_capital=100000, commission=0.001):
        """回测"""
        df = self.generate_signals(df)

        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0
        cummax = df['cum_returns'].cummax()
        max_drawdown = ((df['cum_returns'] - cummax) / cummax).min()

        # 胜率
        trades_df = df[df['position'] != 0]
        if len(trades_df) > 0:
            win_rate = (trades_df['strategy_returns'] > 0).mean()
        else:
            win_rate = 0

        return {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'df': df
        }

    def plot_rsi(self, df):
        """绘制 RSI 图"""
        df = self.calculate_rsi(df)
        df = df.dropna()

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                  gridspec_kw={'height_ratios': [2, 1]})

        # 价格
        axes[0].plot(df.index, df['Close'], label='收盘价', color='black',
                     linewidth=0.8)
        axes[0].set_title(f'{self.name}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # RSI
        axes[1].plot(df.index, df['RSI'], label='RSI', color='purple',
                     linewidth=0.8)
        axes[1].axhline(y=self.overbought, color='red', linestyle='--',
                        linewidth=0.8, label=f'超买 ({self.overbought})')
        axes[1].axhline(y=self.oversold, color='green', linestyle='--',
                        linewidth=0.8, label=f'超卖 ({self.oversold})')
        axes[1].axhline(y=50, color='gray', linestyle='-', linewidth=0.5)

        # 标记超买超卖区域
        axes[1].fill_between(df.index, df['RSI'], self.overbought,
                              where=df['RSI'] > self.overbought,
                              alpha=0.3, color='red')
        axes[1].fill_between(df.index, df['RSI'], self.oversold,
                              where=df['RSI'] < self.oversold,
                              alpha=0.3, color='green')

        axes[1].set_ylim(0, 100)
        axes[1].set_title('RSI')
        axes[1].legend(loc='upper left')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    strategy = RSIStrategy(period=14, overbought=70, oversold=30)
    results = strategy.backtest(df)

    print(f"\n{'='*50}")
    print(f"策略: {results['strategy_name']}")
    print(f"{'='*50}")
    print(f"总收益率:   {results['total_return']:.2%}")
    print(f"年化收益率: {results['annual_return']:.2%}")
    print(f"夏普比率:   {results['sharpe_ratio']:.2f}")
    print(f"最大回撤:   {results['max_drawdown']:.2%}")
    print(f"胜率:       {results['win_rate']:.2%}")

    fig = strategy.plot_rsi(df)
    plt.savefig('rsi_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.3.3 布林带均值回归策略

#### 触上轨做空、触下轨做多

布林带均值回归策略的逻辑是：当价格触及上轨时，认为价格过高，将回归中轨；当价格触及下轨时，认为价格过低，将回归中轨。

**交易规则**：
- 价格触及或突破上轨（$\%B > 1$）→ 做空，目标回归中轨
- 价格触及或突破下轨（$\%B < 0$）→ 做多，目标回归中轨
- 价格回归中轨时平仓

**止损规则**：
- 做空止损：价格继续上涨超过上轨的 $k$ 倍
- 做多止损：价格继续下跌超过下轨的 $k$ 倍

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class BBMeanReversionStrategy:
    """布林带均值回归策略"""

    def __init__(self, period=20, num_std=2.0, exit_at_middle=True):
        """
        参数:
            period: 布林带周期
            num_std: 标准差倍数
            exit_at_middle: 是否在中轨平仓（True），或在对侧轨道平仓（False）
        """
        self.period = period
        self.num_std = num_std
        self.exit_at_middle = exit_at_middle
        self.name = f"布林带均值回归({period},{num_std})"

    def generate_signals(self, df):
        """生成交易信号"""
        df = df.copy()

        # 计算布林带
        df['BB_middle'] = df['Close'].rolling(window=self.period).mean()
        rolling_std = df['Close'].rolling(window=self.period).std()
        df['BB_upper'] = df['BB_middle'] + self.num_std * rolling_std
        df['BB_lower'] = df['BB_middle'] - self.num_std * rolling_std
        df['BB_pctB'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])

        df = df.dropna()

        # 生成持仓信号
        position = 0
        positions = []

        for i in range(len(df)):
            close = df['Close'].iloc[i]
            upper = df['BB_upper'].iloc[i]
            lower = df['BB_lower'].iloc[i]
            middle = df['BB_middle'].iloc[i]

            if position == 0:  # 空仓
                if close <= lower:
                    position = 1   # 触下轨做多
                elif close >= upper:
                    position = -1  # 触上轨做空

            elif position == 1:  # 持多
                if self.exit_at_middle and close >= middle:
                    position = 0   # 回到中轨平仓
                elif not self.exit_at_middle and close >= upper:
                    position = 0   # 到达上轨平仓

            elif position == -1:  # 持空
                if self.exit_at_middle and close <= middle:
                    position = 0   # 回到中轨平仓
                elif not self.exit_at_middle and close <= lower:
                    position = 0   # 到达下轨平仓

            positions.append(position)

        df['position'] = positions
        return df

    def backtest(self, df, initial_capital=100000, commission=0.001):
        """回测"""
        df = self.generate_signals(df)

        df['returns'] = df['Close'].pct_change()
        df['strategy_returns'] = df['position'].shift(1) * df['returns']
        df['trades'] = df['position'].diff().abs()
        df['trade_cost'] = df['trades'] * commission
        df['cum_returns'] = (1 + df['strategy_returns'] - df['trade_cost']).cumprod()
        df['cum_market'] = (1 + df['returns']).cumprod()

        total_return = df['cum_returns'].iloc[-1] - 1
        market_return = df['cum_market'].iloc[-1] - 1
        n_years = len(df) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = df['strategy_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0
        cummax = df['cum_returns'].cummax()
        max_drawdown = ((df['cum_returns'] - cummax) / cummax).min()

        return {
            'strategy_name': self.name,
            'total_return': total_return,
            'market_return': market_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'df': df
        }


# ==================== 运行示例 ====================
if __name__ == "__main__":
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # 中轨平仓
    strategy1 = BBMeanReversionStrategy(period=20, num_std=2.0, exit_at_middle=True)
    results1 = strategy1.backtest(df)

    # 对侧轨道平仓
    strategy2 = BBMeanReversionStrategy(period=20, num_std=2.0, exit_at_middle=False)
    results2 = strategy2.backtest(df)

    print(f"中轨平仓:   收益率={results1['total_return']:.2%}, 夏普={results1['sharpe_ratio']:.2f}")
    print(f"对侧平仓:   收益率={results2['total_return']:.2%}, 夏普={results2['sharpe_ratio']:.2f}")
```

### 6.3.4 均值回归策略的适用条件

均值回归策略并非在所有情况下都有效。以下是关键适用条件：

**1. 序列必须具有均值回归特性**

通过 ADF 检验和 Hurst 指数确认：
- ADF 检验拒绝单位根假设（p < 0.05）
- Hurst 指数 < 0.5
- 半衰期在合理范围内（5-50 个交易日）

**2. 均值回归速度适中**

- 半衰期太短（< 5 天）：回归太快，交易成本可能吞噬利润
- 半衰期太长（> 50 天）：回归太慢，资金利用率低
- 最优范围：10-30 个交易日

**3. 市场环境适合**

- 震荡市场：均值回归策略表现最好
- 低波动率环境：布林带等指标更有效
- 避免在强趋势市场使用

**4. 交易成本可控**

- 均值回归策略交易频率通常较高
- 需要确保交易成本不会吞噬利润
- 适合流动性好、点差小的市场

**5. 有明确的均值水平**

- 均值回归策略需要一个参考均值
- 对于没有明确均衡水平的标的（如加密货币），策略效果可能不佳

### 6.3.5 练习题

**练习 1**：对以下序列进行 ADF 检验，判断哪些是平稳的：
- (a) 随机游走：$P_t = P_{t-1} + \epsilon_t$
- (b) 带漂移的随机游走：$P_t = 0.01 + P_{t-1} + \epsilon_t$
- (c) 平稳 AR(1)：$P_t = 0.5 P_{t-1} + \epsilon_t$
- (d) OU 过程：$P_t = 0.98 P_{t-1} + 0.02 + \epsilon_t$

**练习 2**：编写 Python 代码，计算多个股票的 Hurst 指数和半衰期，找出最适合均值回归策略的股票。

**练习 3**：证明 RSI 的取值范围为 [0, 100]。当连续 $n$ 天上涨时，RSI 等于多少？

**练习 4**：实现一个 RSI 策略的改进版本：加入趋势过滤器（使用 200 日均线），只在价格高于 200 日均线时使用 RSI 超卖信号买入，避免在下跌趋势中"接飞刀"。

**练习 5**：解释为什么均值回归策略在极端行情（如金融危机、黑天鹅事件）中可能失效，并讨论如何通过风险管理来缓解这一问题。

### 6.3.6 练习题参考答案

**练习 1 参考答案**：

```python
import numpy as np
from statsmodels.tsa.stattools import adfuller

np.random.seed(42)
n = 1000
epsilon = np.random.normal(0, 1, n)

# (a) 随机游走
P_a = np.cumsum(epsilon)

# (b) 带漂移的随机游走
P_b = np.cumsum(0.01 + epsilon)

# (c) 平稳 AR(1)
P_c = np.zeros(n)
for i in range(1, n):
    P_c[i] = 0.5 * P_c[i-1] + epsilon[i]

# (d) OU 过程
P_d = np.zeros(n)
for i in range(1, n):
    P_d[i] = 0.98 * P_d[i-1] + 0.02 + epsilon[i]

for name, series in [('随机游走', P_a), ('带漂移随机游走', P_b),
                      ('平稳AR(1)', P_c), ('OU过程', P_d)]:
    result = adfuller(series)
    print(f"{name}: ADF={result[0]:.2f}, p={result[1]:.4f}, "
          f"{'平稳' if result[1] < 0.05 else '非平稳'}")
```

预期结果：
- (a) 随机游走：非平稳（p > 0.05）
- (b) 带漂移的随机游走：非平稳（p > 0.05）
- (c) 平稳 AR(1)：平稳（p < 0.05）
- (d) OU 过程：平稳（p < 0.05）

**练习 2 参考答案**：

```python
import yfinance as yf
import pandas as pd

def find_mean_reversion_candidates(symbols, start='2020-01-01', end='2024-12-31'):
    """寻找最适合均值回归的股票"""
    analyzer = MeanReversionAnalyzer()
    candidates = []

    for symbol in symbols:
        try:
            t = yf.Ticker(symbol)
            df = t.history(start=start, end=end)
            if len(df) < 200:
                continue

            # 计算指标
            adf_result = adfuller(df['Close'])
            p_value = adf_result[1]
            half_life = analyzer.calculate_half_life(df['Close'])
            hurst = analyzer.hurst_exponent(df['Close'])

            candidates.append({
                'symbol': symbol,
                'adf_p_value': p_value,
                'half_life': half_life,
                'hurst': hurst,
                'is_stationary': p_value < 0.05,
                'suitable': (p_value < 0.05 and 5 <= half_life <= 50 and hurst < 0.5)
            })
        except Exception as e:
            print(f"{symbol} 分析失败: {e}")

    result_df = pd.DataFrame(candidates)
    result_df = result_df.sort_values('half_life')

    print("\n适合均值回归的股票:")
    suitable = result_df[result_df['suitable']]
    if len(suitable) > 0:
        print(suitable.to_string(index=False))
    else:
        print("未找到适合均值回归的股票")

    return result_df

# 使用
symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'GLD', 'SLV', 'USO',
           'XOM', 'JPM', 'JNJ', 'PG']
results = find_mean_reversion_candidates(symbols)
```

**练习 3 参考答案**：

RSI 的取值范围证明：

$$
\text{RSI} = 100 \times \frac{\overline{U}}{\overline{U} + \overline{D}}
$$

由于 $\overline{U} \geq 0$ 和 $\overline{D} \geq 0$：

- 当 $\overline{D} = 0$（连续上涨，无下跌）：$\text{RSI} = 100 \times \frac{\overline{U}}{\overline{U}} = 100$
- 当 $\overline{U} = 0$（连续下跌，无上涨）：$\text{RSI} = 100 \times \frac{0}{\overline{D}} = 0$
- 一般情况：$0 \leq \frac{\overline{U}}{\overline{U} + \overline{D}} \leq 1$，因此 $0 \leq \text{RSI} \leq 100$

当连续 $n$ 天上涨时，$\overline{D} = 0$，$\text{RSI} = 100$。

**练习 4 参考答案**：

```python
class RSITrendFilteredStrategy:
    """带趋势过滤的 RSI 策略"""

    def __init__(self, rsi_period=14, ma_period=200,
                 overbought=70, oversold=30):
        self.rsi_period = rsi_period
        self.ma_period = ma_period
        self.overbought = overbought
        self.oversold = oversold

    def generate_signals(self, df):
        df = df.copy()

        # 计算 RSI
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.ewm(alpha=1/self.rsi_period).mean()
        avg_loss = loss.ewm(alpha=1/self.rsi_period).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # 计算趋势过滤器
        df['MA_200'] = df['Close'].rolling(window=self.ma_period).mean()
        df['above_ma'] = df['Close'] > df['MA_200']

        # 生成信号（只在价格高于200日均线时做多）
        df['position'] = 0
        # 做多条件：RSI 超卖 AND 价格在均线上方
        long_cond = (df['RSI'] < self.oversold) & df['above_ma']
        # 做空条件：RSI 超买 AND 价格在均线下方
        short_cond = (df['RSI'] > self.overbought) & (~df['above_ma'])

        df.loc[long_cond, 'position'] = 1
        df.loc[short_cond, 'position'] = -1

        return df
```

**练习 5 参考答案**：

均值回归策略在极端行情中失效的原因：

1. **均值发生位移**：极端事件可能导致均衡价格发生永久性变化（结构性断裂），此时回归到旧均值不再合理。例如，金融危机后某些股票的估值水平可能永久降低。

2. **均值回归速度急剧变化**：极端行情中，半衰期可能从几天变为几个月甚至更长，导致策略持仓时间远超预期。

3. **波动率飙升**：极端行情中波动率急剧上升，布林带等指标的带宽大幅扩大，使得"触及轨道"的条件难以满足，或触及后的回归幅度远小于预期。

4. **流动性枯竭**：极端行情中市场流动性可能急剧下降，导致无法按预期价格执行交易，滑点大幅增加。

5. **相关性崩溃**：配对交易等策略依赖的资产间相关性在极端行情中可能完全消失。

**缓解措施**：

1. **设置硬止损**：对每笔交易设置最大亏损比例（如 5%），防止单笔交易造成过大损失
2. **动态调整仓位**：根据波动率调整仓位大小，高波动时降低仓位
3. **市场状态识别**：使用 VIX 等指标判断市场状态，在极端波动时暂停策略
4. **分散化**：不要将所有资金投入单一均值回归策略，与其他策略组合
5. **使用 VaR 限制**：设置组合级别的 VaR 限制，控制整体风险暴露

---

## 6.4 统计套利

统计套利（Statistical Arbitrage，简称 StatArb）是量化交易中最精妙的策略之一。它利用两个或多个资产之间的统计关系进行交易，通过对冲消除大部分市场风险，从而获得相对稳定的收益。

### 6.4.1 协整（Cointegration）

#### 协整的定义与数学推导

**协整**的概念由 Engle 和 Granger 于1987年提出（因此获得2003年诺贝尔经济学奖）。

**定义**：如果两个时间序列 $X_t$ 和 $Y_t$ 都是 $I(d)$（$d$ 阶单整，即需要差分 $d$ 次才能平稳），但存在一个线性组合 $\beta_1 X_t + \beta_2 Y_t$ 是 $I(d-b)$（其中 $b > 0$），则称 $X_t$ 和 $Y_t$ 存在**$(d, b)$ 阶协整关系**。

最常见的情形是：两个 $I(1)$ 序列（非平稳，一阶差分后平稳）的某个线性组合是 $I(0)$（平稳）。

**数学表达**：

设 $X_t$ 和 $Y_t$ 都是非平稳的 $I(1)$ 过程：

$$
X_t = X_{t-1} + u_t, \quad u_t \sim I(0)
$$

$$
Y_t = Y_{t-1} + v_t, \quad v_t \sim I(0)
$$

如果存在 $\beta$ 使得：

$$
Z_t = Y_t - \beta X_t \sim I(0)
$$

则 $X_t$ 和 $Y_t$ 存在协整关系，$\beta$ 称为**协整向量**，$Z_t$ 称为**协整残差**或**价差（Spread）**。

**直观理解**：

虽然 $X_t$ 和 $Y_t$ 各自都在"随机游走"（没有固定均值），但它们之间存在一种长期均衡关系。当它们偏离这种均衡关系时，价差 $Z_t$ 会倾向于回归零。

**类比**：想象两个人各自在随机行走，但他们之间用一根弹簧连接。虽然每个人的路径都是不可预测的，但他们之间的距离（弹簧长度）倾向于保持在一个固定范围内。

**与相关的区别**：

| 维度 | 相关性 | 协整 |
|------|--------|------|
| 度量 | 短期线性关系 | 长期均衡关系 |
| 平稳性要求 | 不要求 | 要求各自非平稳，但线性组合平稳 |
| 用途 | 短期预测 | 长期均衡交易 |
| 例子 | 两只股票日收益率的相关系数 | 两只股票价格的协整关系 |

**关键区别**：两个随机游走序列之间的相关系数可能很高（伪回归问题），但它们之间不一定存在协整关系。协整检验比相关分析更有意义。

#### Engle-Granger 两步法

**Engle-Granger 两步法**是最简单的协整检验方法，适用于两个变量的情形。

**第一步：协整回归**

对 $Y_t$ 和 $X_t$ 做 OLS 回归：

$$
Y_t = \alpha + \beta X_t + \epsilon_t
$$

得到残差 $\hat{\epsilon}_t = Y_t - \hat{\alpha} - \hat{\beta} X_t$。

**第二步：对残差做 ADF 检验**

$$
\Delta \hat{\epsilon}_t = \gamma \hat{\epsilon}_{t-1} + \sum_{i=1}^{p} \delta_i \Delta \hat{\epsilon}_{t-i} + u_t
$$

原假设 $H_0$：$\gamma = 0$（残差存在单位根，即不存在协整）

如果拒绝 $H_0$（ADF 统计量 < 临界值），则认为存在协整关系。

**注意**：Engle-Granger 检验的临界值与标准 ADF 检验不同，需要使用 MacKinnon 临界值（因为残差是基于估计得到的，而非直接观测）。

**局限性**：
- 只适用于两个变量
- 假设只有一个协整关系
- 对样本量敏感
- 第一步 OLS 回归中，变量选择会影响结果（谁做因变量、谁做自变量）

#### Johansen 检验

**Johansen 检验**克服了 Engle-Granger 方法的局限性，可以同时处理多个变量并检测多个协整关系。

**向量误差修正模型（VECM）**：

$$
\Delta \mathbf{X}_t = \Pi \mathbf{X}_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta \mathbf{X}_{t-i} + \mathbf{u}_t
$$

其中 $\Pi = \alpha \beta'$，$\alpha$ 是调整系数矩阵，$\beta$ 是协整向量矩阵。

**关键矩阵**：

$$
\Pi = \alpha \beta' = \begin{pmatrix} \alpha_{11} & \alpha_{12} \\ \alpha_{21} & \alpha_{22} \end{pmatrix} \begin{pmatrix} \beta_{11} & \beta_{12} \\ \beta_{21} & \beta_{22} \end{pmatrix}
$$

- $\text{rank}(\Pi) = 0$：不存在协整关系
- $\text{rank}(\Pi) = r$（$0 < r < n$）：存在 $r$ 个协整关系
- $\text{rank}(\Pi) = n$：所有变量都是平稳的

**两种检验**：

1. **迹检验（Trace Test）**：

$$
\lambda_{\text{trace}}(r) = -T \sum_{i=r+1}^{n} \ln(1 - \hat{\lambda}_i)
$$

原假设：最多存在 $r$ 个协整关系。

2. **最大特征值检验（Max Eigenvalue Test）**：

$$
\lambda_{\max}(r, r+1) = -T \ln(1 - \hat{\lambda}_{r+1})
$$

原假设：存在 $r$ 个协整关系 vs 备择假设：存在 $r+1$ 个协整关系。

其中 $\hat{\lambda}_i$ 是 $\Pi$ 矩阵的第 $i$ 大特征值，$T$ 是样本量。

#### Python 实现协整检验

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class CointegrationAnalyzer:
    """协整分析工具"""

    @staticmethod
    def engle_granger_test(y, x, maxlag=5):
        """
        Engle-Granger 两步法协整检验

        参数:
            y: pd.Series, 因变量
            x: pd.Series, 自变量
            maxlag: ADF 检验的最大滞后阶数
        返回:
            dict 包含检验结果
        """
        from statsmodels.regression.linear_model import OLS
        from statsmodels.tools.tools import add_constant

        # 第一步：OLS 回归
        X = add_constant(x)
        model = OLS(y, X).fit()
        residuals = model.resid

        # 第二步：对残差做 ADF 检验
        adf_result = adfuller(residuals, maxlag=maxlag)

        print(f"\n{'='*50}")
        print("Engle-Granger 协整检验")
        print(f"{'='*50}")
        print(f"协整系数 (beta): {model.params.iloc[1]:.4f}")
        print(f"残差 ADF 统计量: {adf_result[0]:.4f}")
        print(f"残差 ADF p 值:   {adf_result[1]:.4f}")
        print(f"结论: {'存在协整关系' if adf_result[1] < 0.05 else '不存在协整关系'}")

        return {
            'beta': model.params.iloc[1],
            'alpha': model.params.iloc[0],
            'adf_stat': adf_result[0],
            'p_value': adf_result[1],
            'residuals': residuals,
            'is_cointegrated': adf_result[1] < 0.05
        }

    @staticmethod
    def johansen_test(data, det_order=-1, k_ar_diff=1):
        """
        Johansen 协整检验

        参数:
            data: pd.DataFrame, 包含多个变量的数据
            det_order: 确定性趋势阶数 (-1=无, 0=常数, 1=趋势)
            k_ar_diff: VAR 模型的差分滞后阶数
        返回:
            dict 包含检验结果
        """
        result = coint_johansen(data.values, det_order, k_ar_diff)

        print(f"\n{'='*50}")
        print("Johansen 协整检验")
        print(f"{'='*50}")

        # 迹检验
        print("\n迹检验 (Trace Test):")
        print(f"{'原假设':<20} {'迹统计量':<15} {'临界值(5%)':<15} {'结论'}")
        for i in range(len(result.trace_stat)):
            h0 = f"最多 {i} 个协整关系"
            stat = result.trace_stat[i]
            cv = result.cvt[i, 1]  # 5% 临界值
            reject = "拒绝" if stat > cv else "不拒绝"
            print(f"{h0:<20} {stat:<15.2f} {cv:<15.2f} {reject}")

        # 最大特征值检验
        print("\n最大特征值检验 (Max Eigenvalue Test):")
        print(f"{'原假设':<20} {'统计量':<15} {'临界值(5%)':<15} {'结论'}")
        for i in range(len(result.max_eig_stat)):
            h0 = f"存在 {i} 个协整关系"
            stat = result.max_eig_stat[i]
            cv = result.cvm[i, 1]  # 5% 临界值
            reject = "拒绝" if stat > cv else "不拒绝"
            print(f"{h0:<20} {stat:<15.2f} {cv:<15.2f} {reject}")

        # 协整向量
        print(f"\n协整向量（标准化第一个变量）:")
        for i in range(min(result.eig.shape[0], result.evec.shape[1])):
            vec = result.evec[:, i]
            vec = vec / vec[0]  # 标准化
            print(f"  向量 {i+1}: {vec.round(4)}")

        return {
            'trace_stat': result.trace_stat,
            'max_eig_stat': result.max_eig_stat,
            'eigenvalues': result.eig,
            'eigenvectors': result.evec,
            'cvt': result.cvt,
            'cvm': result.cvm
        }

    @staticmethod
    def find_cointegrated_pairs(data, significance=0.05):
        """
        寻找协整交易对

        参数:
            data: pd.DataFrame, 列为各资产的价格序列
            significance: 显著性水平
        返回:
            list of tuples, 协整的股票对及其统计量
        """
        n = data.shape[1]
        pairs = []
        keys = data.columns

        print(f"\n{'='*60}")
        print(f"协整交易对筛选（{n} 只股票，共 {n*(n-1)//2} 对）")
        print(f"{'='*60}")

        for i in range(n):
            for j in range(i + 1, n):
                # 使用 statsmodels 的 coint 函数
                score, pvalue, _ = coint(data[keys[i]], data[keys[j]])

                if pvalue < significance:
                    pairs.append((keys[i], keys[j], pvalue, score))
                    print(f"  {keys[i]} - {keys[j]}: p={pvalue:.4f} (协整!)")
                elif pvalue < 0.10:
                    print(f"  {keys[i]} - {keys[j]}: p={pvalue:.4f} (边际)")

        # 按p值排序
        pairs.sort(key=lambda x: x[2])

        print(f"\n找到 {len(pairs)} 对协整关系（p < {significance})")

        return pairs


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取相关行业股票数据
    symbols = ['JPM', 'BAC', 'GS', 'MS', 'WFC']  # 银行股
    data = {}

    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start='2020-01-01', end='2024-12-31')
        data[symbol] = df['Close']

    prices_df = pd.DataFrame(data).dropna()

    # Engle-Granger 检验
    analyzer = CointegrationAnalyzer()
    eg_result = analyzer.engle_granger_test(
        prices_df['JPM'], prices_df['BAC']
    )

    # Johansen 检验
    johansen_result = analyzer.johansen_test(prices_df)

    # 寻找协整交易对
    coint_pairs = analyzer.find_cointegrated_pairs(prices_df)

    # 绘制协整残差
    if eg_result['is_cointegrated']:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # 价格
        axes[0].plot(prices_df.index, prices_df['JPM'], label='JPM')
        axes[0].plot(prices_df.index, prices_df['BAC'], label='BAC')
        axes[0].set_title('JPM vs BAC 价格走势')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 协整残差
        residuals = eg_result['residuals']
        axes[1].plot(residuals.index, residuals, color='purple')
        axes[1].axhline(y=residuals.mean(), color='red', linestyle='--')
        axes[1].axhline(y=residuals.mean() + 2*residuals.std(),
                        color='red', linestyle=':', alpha=0.5)
        axes[1].axhline(y=residuals.mean() - 2*residuals.std(),
                        color='red', linestyle=':', alpha=0.5)
        axes[1].set_title('协整残差（价差）')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('cointegration_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
```

### 6.4.2 配对交易（Pairs Trading）

配对交易是统计套利中最经典的策略，由 Nunzio Tartaglia 在摩根士丹利于1980年代开发。

#### 交易对筛选

**筛选标准**：

1. **基本面相似**：同行业、同规模、相似业务模式
2. **经济逻辑**：受相同宏观因素影响
3. **统计检验**：通过协整检验（p < 0.05）
4. **价差特性**：半衰期适中（5-50天）
5. **流动性**：日均成交额足够大

**筛选流程**：

```
候选股票池 → 基本面筛选 → 协整检验 → 半衰期筛选 → 流动性筛选 → 最终交易对
```

#### 价差计算与标准化

**价差（Spread）** 的计算：

$$
S_t = Y_t - \hat{\beta} X_t
$$

其中 $\hat{\beta}$ 是协整回归的系数。

**标准化价差（Z-Score）**：

$$
Z_t = \frac{S_t - \mu_S}{\sigma_S}
$$

其中 $\mu_S$ 和 $\sigma_S$ 是价差的滚动均值和标准差。

使用滚动窗口计算：

$$
\mu_{S,t} = \frac{1}{n} \sum_{i=0}^{n-1} S_{t-i}
$$

$$
\sigma_{S,t} = \sqrt{\frac{1}{n} \sum_{i=0}^{n-1} (S_{t-i} - \mu_{S,t})^2}
$$

#### Z-Score 信号

**交易规则**：

| 条件 | 操作 |
|------|------|
| $Z_t > z_{\text{entry}}$（如 2.0） | 做空价差：做空 $Y$，做多 $X$ |
| $Z_t < -z_{\text{entry}}$（如 -2.0） | 做多价差：做多 $Y$，做空 $X$ |
| $|Z_t| < z_{\text{exit}}$（如 0.5） | 平仓 |
| $|Z_t| > z_{\text{stop}}$（如 3.5） | 止损平仓 |

**仓位比例**：

为确保交易是**市场中性**的，需要按协整系数 $\hat{\beta}$ 分配仓位：

$$
\text{做多 } X \text{ 的数量} = 1
$$

$$
\text{做空 } Y \text{ 的数量} = \hat{\beta}
$$

如果 $\hat{\beta} = 0.8$，则做多 1 单位 $X$ 的同时做空 0.8 单位 $Y$。

更精确地，按价格调整：

$$
\text{Dollar 仓位}_X = \text{总资金} \times w
$$

$$
\text{Dollar 仓位}_Y = \text{总资金} \times w \times \hat{\beta} \times \frac{P_X}{P_Y}
$$

其中 $w$ 为分配给该交易对的资金比例。

#### 进出场规则

**完整交易流程**：

1. **监控**：持续计算 Z-Score
2. **入场**：当 $|Z_t| > z_{\text{entry}}$ 时开仓
3. **持有**：等待价差回归
4. **出场**：
   - 正常出场：$|Z_t| < z_{\text{exit}}$
   - 止损出场：$|Z_t| > z_{\text{stop}}$
   - 时间止损：持仓超过最大时间
5. **风控**：单对最大亏损限制

#### Python 完整实现（含回测）

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class PairsTradingStrategy:
    """配对交易策略"""

    def __init__(self, symbol_y, symbol_x, lookback=20,
                 entry_z=2.0, exit_z=0.5, stop_z=3.5):
        """
        参数:
            symbol_y: 做多/做空标的Y
            symbol_x: 做空/做多标的X
            lookback: Z-Score 滚动窗口
            entry_z: 入场 Z-Score 阈值
            exit_z: 出场 Z-Score 阈值
            stop_z: 止损 Z-Score 阈值
        """
        self.symbol_y = symbol_y
        self.symbol_x = symbol_x
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.name = f"配对交易({symbol_y},{symbol_x})"

    def estimate_hedge_ratio(self, prices_y, prices_x, method='OLS'):
        """
        估计对冲比率（协整系数）

        参数:
            prices_y: Y 的价格序列
            prices_x: X 的价格序列
            method: 'OLS' 或 'TLS'（Total Least Squares）
        返回:
            float, 对冲比率 beta
        """
        if method == 'OLS':
            X = add_constant(prices_x)
            model = OLS(prices_y, X).fit()
            beta = model.params.iloc[1]
        elif method == 'TLS':
            # Total Least Squares（正交回归）
            # 使用 PCA 的第一主成分
            from sklearn.decomposition import PCA
            matrix = np.column_stack([prices_x, prices_y])
            pca = PCA(n_components=1)
            pca.fit(matrix)
            beta = pca.components_[0][1] / pca.components_[0][0]
        else:
            raise ValueError(f"未知方法: {method}")

        return beta

    def calculate_spread(self, prices_y, prices_x, beta):
        """计算价差"""
        return prices_y - beta * prices_x

    def calculate_zscore(self, spread, lookback=None):
        """计算滚动 Z-Score"""
        if lookback is None:
            lookback = self.lookback

        rolling_mean = spread.rolling(window=lookback).mean()
        rolling_std = spread.rolling(window=lookback).std()

        zscore = (spread - rolling_mean) / rolling_std
        return zscore, rolling_mean, rolling_std

    def generate_signals(self, prices_y, prices_x):
        """生成交易信号"""
        # 估计对冲比率
        self.beta = self.estimate_hedge_ratio(prices_y, prices_x)

        # 计算价差和 Z-Score
        spread = self.calculate_spread(prices_y, prices_x, self.beta)
        zscore, _, _ = self.calculate_zscore(spread)

        # 创建信号 DataFrame
        signals = pd.DataFrame({
            'price_y': prices_y,
            'price_x': prices_x,
            'spread': spread,
            'zscore': zscore
        })

        signals = signals.dropna()

        # 生成持仓信号
        # position: 1=做多价差(做多Y做空X), -1=做空价差(做空Y做多X), 0=空仓
        position = 0
        positions = []

        for i in range(len(signals)):
            z = signals['zscore'].iloc[i]

            if position == 0:  # 空仓
                if z > self.entry_z:
                    position = -1  # 价差过高，做空价差
                elif z < -self.entry_z:
                    position = 1   # 价差过低，做多价差

            elif position == 1:  # 做多价差
                if z > self.exit_z:
                    position = 0   # 正常出场
                elif z < -self.stop_z:
                    position = 0   # 止损

            elif position == -1:  # 做空价差
                if z < -self.exit_z:
                    position = 0   # 正常出场
                elif z > self.stop_z:
                    position = 0   # 止损

            positions.append(position)

        signals['position'] = positions

        return signals

    def backtest(self, prices_y, prices_x, initial_capital=100000,
                 commission=0.001):
        """
        回测配对交易策略

        返回:
            dict 包含回测结果
        """
        signals = self.generate_signals(prices_y, prices_x)

        # 计算每腿收益
        returns_y = prices_y.pct_change()
        returns_x = prices_x.pct_change()

        # 策略收益 = position * (returns_y - beta * returns_x)
        # 注意：做多价差时做多Y做空X，做空价差时做空Y做多X
        signals['returns_y'] = returns_y
        signals['returns_x'] = returns_x
        signals['spread_returns'] = signals['position'].shift(1) * (
            signals['returns_y'] - self.beta * signals['returns_x']
        )

        # 交易成本（双边）
        signals['trades'] = signals['position'].diff().abs()
        # 配对交易涉及两只股票，成本翻倍
        signals['trade_cost'] = signals['trades'] * commission * 2

        # 净收益
        signals['net_returns'] = signals['spread_returns'] - signals['trade_cost']

        # 累计收益
        signals['cum_returns'] = (1 + signals['net_returns']).cumprod()

        # 统计指标
        total_return = signals['cum_returns'].iloc[-1] - 1
        n_years = len(signals) / 252
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_vol = signals['net_returns'].std() * np.sqrt(252)
        sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0

        cummax = signals['cum_returns'].cummax()
        max_drawdown = ((signals['cum_returns'] - cummax) / cummax).min()

        # 交易统计
        total_trades = int(signals['trades'].sum() / 2)  # 每次开仓+平仓算1次
        winning_trades = len(signals[signals['net_returns'] > 0])
        win_rate = winning_trades / max(len(signals[signals['net_returns'] != 0]), 1)

        return {
            'strategy_name': self.name,
            'beta': self.beta,
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': total_trades,
            'signals': signals
        }

    def plot_results(self, signals):
        """绘制回测结果"""
        fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)

        # 价格
        axes[0].plot(signals.index, signals['price_y'], label=f'{self.symbol_y}')
        axes[0].plot(signals.index, signals['price_x'], label=f'{self.symbol_x}')
        axes[0].set_title(f'{self.name} - 价格走势')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 价差
        axes[1].plot(signals.index, signals['spread'], color='purple')
        axes[1].axhline(y=signals['spread'].mean(), color='red', linestyle='--')
        axes[1].set_title('价差')
        axes[1].grid(True, alpha=0.3)

        # Z-Score
        axes[2].plot(signals.index, signals['zscore'], color='blue')
        axes[2].axhline(y=self.entry_z, color='red', linestyle='--', label=f'入场 ({self.entry_z})')
        axes[2].axhline(y=-self.entry_z, color='green', linestyle='--', label=f'入场 (-{self.entry_z})')
        axes[2].axhline(y=self.exit_z, color='orange', linestyle=':', label=f'出场 ({self.exit_z})')
        axes[2].axhline(y=-self.exit_z, color='orange', linestyle=':')
        axes[2].axhline(y=self.stop_z, color='black', linestyle='-', label=f'止损 ({self.stop_z})')
        axes[2].axhline(y=-self.stop_z, color='black', linestyle='-')
        axes[2].fill_between(signals.index, signals['zscore'], self.entry_z,
                              where=signals['zscore'] > self.entry_z,
                              alpha=0.3, color='red')
        axes[2].fill_between(signals.index, signals['zscore'], -self.entry_z,
                              where=signals['zscore'] < -self.entry_z,
                              alpha=0.3, color='green')
        axes[2].set_title('Z-Score')
        axes[2].legend(loc='upper left')
        axes[2].grid(True, alpha=0.3)

        # 持仓与累计收益
        ax4 = axes[3]
        ax4_twin = ax4.twinx()
        ax4.plot(signals.index, signals['position'], color='blue',
                 drawstyle='steps-post', label='持仓')
        ax4_twin.plot(signals.index, signals['cum_returns'], color='red',
                      linewidth=0.8, label='累计收益')
        ax4.set_title('持仓与累计收益')
        ax4.set_ylabel('持仓')
        ax4_twin.set_ylabel('累计收益')
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    symbol_y = 'JPM'  # 摩根大通
    symbol_x = 'BAC'  # 美国银行

    ticker_y = yf.Ticker(symbol_y)
    ticker_x = yf.Ticker(symbol_x)

    df_y = ticker_y.history(start='2020-01-01', end='2024-12-31')
    df_x = ticker_x.history(start='2020-01-01', end='2024-12-31')

    prices_y = df_y['Close']
    prices_x = df_x['Close']

    # 对齐日期
    common_idx = prices_y.index.intersection(prices_x.index)
    prices_y = prices_y.loc[common_idx]
    prices_x = prices_x.loc[common_idx]

    # 协整检验
    score, pvalue, _ = coint(prices_y, prices_x)
    print(f"协整检验: p 值 = {pvalue:.4f} ({'协整' if pvalue < 0.05 else '不协整'})")

    # 配对交易
    strategy = PairsTradingStrategy(
        symbol_y=symbol_y, symbol_x=symbol_x,
        lookback=20, entry_z=2.0, exit_z=0.5, stop_z=3.5
    )

    results = strategy.backtest(prices_y, prices_x)

    print(f"\n{'='*50}")
    print(f"策略: {results['strategy_name']}")
    print(f"对冲比率 (beta): {results['beta']:.4f}")
    print(f"{'='*50}")
    print(f"总收益率:   {results['total_return']:.2%}")
    print(f"年化收益率: {results['annual_return']:.2%}")
    print(f"年化波动率: {results['annual_vol']:.2%}")
    print(f"夏普比率:   {results['sharpe_ratio']:.2f}")
    print(f"最大回撤:   {results['max_drawdown']:.2%}")
    print(f"胜率:       {results['win_rate']:.2%}")
    print(f"交易次数:   {results['total_trades']}")

    # 绘图
    fig = strategy.plot_results(results['signals'])
    plt.savefig('pairs_trading.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.4.3 多腿统计套利

#### 一篮子股票的协整关系

当涉及多个资产时，需要使用**多元协整分析**。

**价差定义**：

对于 $n$ 个资产的价格向量 $\mathbf{P}_t = (P_{1,t}, P_{2,t}, \ldots, P_{n,t})'$，协整关系为：

$$
\mathbf{\beta}' \mathbf{P}_t = \epsilon_t, \quad \epsilon_t \sim I(0)
$$

其中 $\mathbf{\beta} = (\beta_1, \beta_2, \ldots, \beta_n)'$ 是协整向量。

**交易逻辑**：

当篮子价差偏离均值时：
- 做多低估的资产，做空高估的资产
- 仓位按协整向量 $\mathbf{\beta}$ 的比例分配

**Python 实现（多腿统计套利）**：

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from sklearn.decomposition import PCA


class BasketStatArb:
    """多腿统计套利策略"""

    def __init__(self, symbols, lookback=60, entry_z=2.0, exit_z=0.5):
        self.symbols = symbols
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def find_cointegration(self, prices_df):
        """使用 Johansen 检验寻找协整关系"""
        result = coint_johansen(prices_df.values, det_order=-1, k_ar_diff=1)

        # 确定协整秩
        n_coint = 0
        for i in range(len(result.trace_stat)):
            if result.trace_stat[i] > result.cvt[i, 1]:  # 5% 临界值
                n_coint = i + 1
            else:
                break

        print(f"协整秩: {n_coint}")

        if n_coint > 0:
            # 获取第一个协整向量
            beta = result.evec[:, 0]
            beta = beta / beta[0]  # 标准化
            print(f"协整向量: {beta.round(4)}")
            return beta, n_coint
        else:
            print("未发现协整关系")
            return None, 0

    def calculate_spread(self, prices_df, beta):
        """计算篮子价差"""
        spread = prices_df.values @ beta
        return pd.Series(spread, index=prices_df.index, name='spread')

    def generate_signals(self, prices_df, beta):
        """生成交易信号"""
        spread = self.calculate_spread(prices_df, beta)

        # 滚动 Z-Score
        rolling_mean = spread.rolling(window=self.lookback).mean()
        rolling_std = spread.rolling(window=self.lookback).std()
        zscore = (spread - rolling_mean) / rolling_std

        # 信号
        position = 0
        positions = []

        for z in zscore:
            if position == 0:
                if z > self.entry_z:
                    position = -1
                elif z < -self.entry_z:
                    position = 1
            elif position == 1:
                if z > self.exit_z:
                    position = 0
            elif position == -1:
                if z < -self.exit_z:
                    position = 0
            positions.append(position)

        signals = pd.DataFrame({
            'spread': spread,
            'zscore': zscore,
            'position': positions
        }, index=prices_df.index)

        return signals


# 运行示例
if __name__ == "__main__":
    symbols = ['JPM', 'BAC', 'GS', 'MS']
    data = {}
    for s in symbols:
        t = yf.Ticker(s)
        df = t.history(start='2020-01-01', end='2024-12-31')
        data[s] = df['Close']

    prices_df = pd.DataFrame(data).dropna()

    basket = BasketStatArb(symbols)
    beta, n_coint = basket.find_cointegration(prices_df)

    if beta is not None:
        signals = basket.generate_signals(prices_df, beta)
        print(f"\n信号统计:")
        print(f"  做多信号: {(signals['position'] == 1).sum()}")
        print(f"  做空信号: {(signals['position'] == -1).sum()}")
```

### 6.4.4 练习题

**练习 1**：解释为什么两个高度相关的随机游走序列不一定存在协整关系。构造两个模拟序列来验证这一点。

**练习 2**：编写 Python 代码，从 S&P 500 成分股中筛选出至少 5 对具有协整关系的股票对。要求：
- 使用 Engle-Granger 检验
- p 值 < 0.01
- 半衰期在 10-30 天之间

**练习 3**：在配对交易中，为什么使用滚动 Z-Score 而不是全样本 Z-Score？使用全样本 Z-Score 会导致什么问题？

**练习 4**：改进配对交易策略，加入以下增强功能：
- (a) 使用 Kalman Filter 动态估计对冲比率
- (b) 使用 GARCH 模型估计波动率来调整 Z-Score 阈值

**练习 5**：讨论配对交易策略的主要风险，以及如何在实盘中监控和管理这些风险。

### 6.4.5 练习题参考答案

**练习 1 参考答案**：

两个高度相关的随机游走不一定协整，因为相关性度量的是短期线性关系，而协整要求的是长期均衡关系。

```python
import numpy as np
from statsmodels.tsa.stattools import adfuller, coint

np.random.seed(42)
n = 1000

# 两个独立的随机游走（但可能高度相关）
epsilon1 = np.random.normal(0, 1, n)
epsilon2 = np.random.normal(0, 1, n)

# 使它们相关：加入共同成分
common = np.random.normal(0, 2, n)
X = np.cumsum(0.3 * common + epsilon1)
Y = np.cumsum(0.3 * common + epsilon2)

# 相关系数
corr = np.corrcoef(X, Y)[0, 1]
print(f"价格相关系数: {corr:.4f}")

# 协整检验
_, pvalue, _ = coint(X, Y)
print(f"协整检验 p 值: {pvalue:.4f}")

# 残差 ADF 检验
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
model = OLS(Y, add_constant(X)).fit()
residuals = model.resid
adf_result = adfuller(residuals)
print(f"残差 ADF p 值: {adf_result[1]:.4f}")
```

结果可能显示：价格高度相关，但不存在协整关系。这是因为两个随机游走虽然受共同因素驱动，但它们之间的"距离"（残差）本身也是非平稳的。

**练习 2 参考答案**：

```python
import yfinance as yf
import pandas as pd
from statsmodels.tsa.stattools import coint

def find_cointegrated_pairs(symbols, start='2020-01-01', end='2024-12-31'):
    """从股票池中筛选协整交易对"""
    # 获取数据
    data = {}
    for symbol in symbols:
        try:
            t = yf.Ticker(symbol)
            df = t.history(start=start, end=end)
            if len(df) > 200:
                data[symbol] = df['Close']
        except:
            pass

    prices_df = pd.DataFrame(data).dropna()
    print(f"成功获取 {len(prices_df.columns)} 只股票的数据")

    # 筛选协整对
    coint_pairs = []
    columns = prices_df.columns
    n = len(columns)

    for i in range(n):
        for j in range(i + 1, n):
            try:
                score, pvalue, _ = coint(prices_df[columns[i]], prices_df[columns[j]])
                if pvalue < 0.01:
                    # 计算半衰期
                    y = prices_df[columns[j]]
                    x = prices_df[columns[i]]
                    X = add_constant(x)
                    model = OLS(y, X).fit()
                    residuals = model.resid
                    lag_resid = residuals.shift(1).dropna()
                    diff_resid = residuals.diff().dropna()
                    phi = np.polyfit(lag_resid, diff_resid.loc[lag_resid.index], 1)[0]
                    if phi < 0:
                        half_life = -np.log(2) / np.log(1 + phi)
                        if 10 <= half_life <= 30:
                            coint_pairs.append({
                                'pair': (columns[i], columns[j]),
                                'p_value': pvalue,
                                'half_life': half_life,
                                'beta': model.params.iloc[1]
                            })

            except:
                continue

    # 排序
    coint_pairs.sort(key=lambda x: x['p_value'])

    print(f"\n找到 {len(coint_pairs)} 对满足条件的协整交易对:")
    for pair in coint_pairs[:10]:
        print(f"  {pair['pair'][0]}-{pair['pair'][1]}: "
              f"p={pair['p_value']:.4f}, 半衰期={pair['half_life']:.1f}天, "
              f"beta={pair['beta']:.4f}")

    return coint_pairs

# 使用
sp500_sample = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
                'JPM', 'BAC', 'GS', 'WFC', 'JNJ', 'PG', 'KO', 'PEP',
                'XOM', 'CVX', 'PFE', 'UNH', 'HD']
pairs = find_cointegrated_pairs(sp500_sample)
```

**练习 3 参考答案**：

使用滚动 Z-Score 而非全样本 Z-Score 的原因：

1. **避免前视偏差**：全样本 Z-Score 使用了未来数据来计算均值和标准差，这在实盘中是不可获得的。使用全样本 Z-Score 会导致回测结果过于乐观。

2. **适应结构性变化**：资产的均衡关系可能随时间变化。滚动窗口可以适应这种变化，而全样本统计量会被历史数据"锚定"。

3. **更合理的阈值**：全样本 Z-Score 的分布可能不服从标准正态分布（因为使用了未来信息），导致阈值设定不准确。

使用全样本 Z-Score 会导致的问题：
- 回测中的信号看起来非常好，但实盘中完全不可用
- 入场信号可能永远不会触发（因为全样本标准差可能很大）
- 出场信号可能过于频繁（因为全样本均值可能不适合当前市场环境）

**练习 4 参考答案**：

(a) 使用 Kalman Filter 动态估计对冲比率：

```python
from pykalman import KalmanFilter

def kalman_hedge_ratio(prices_y, prices_x):
    """使用 Kalman Filter 动态估计对冲比率"""
    # 状态空间模型:
    # 状态: beta_t (对冲比率)
    # 观测: y_t = beta_t * x_t + epsilon_t

    delta = 1e-4  # 状态转移方差
    obs_cov = 0.01  # 观测方差

    # 构造观测矩阵
    X = prices_x.values.reshape(-1, 1)
    Y = prices_y.values.reshape(-1, 1)

    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=1,
        initial_state_mean=1.0,
        initial_state_covariance=1.0,
        transition_matrices=np.array([[1.0]]),
        observation_matrices=X,
        observation_covariance=np.array([[obs_cov]]),
        transition_covariance=np.array([[delta]])
    )

    state_means, _ = kf.filter(Y)
    return state_means.flatten()
```

(b) 使用 GARCH 波动率调整阈值：

```python
from arch import arch_model

def garch_adjusted_zscore(spread, entry_z=2.0):
    """使用 GARCH 波动率调整 Z-Score 阈值"""
    # 拟合 GARCH(1,1) 模型
    returns = spread.pct_change().dropna() * 100
    model = arch_model(returns, vol='Garch', p=1, q=1)
    result = model.fit(disp='off')

    # 条件波动率预测
    cond_vol = result.conditional_volatility / 100  # 转回原始尺度

    # 动态 Z-Score
    rolling_mean = spread.rolling(window=20).mean()
    dynamic_z = (spread - rolling_mean) / cond_vol

    # 动态阈值
    vol_ratio = cond_vol / cond_vol.mean()
    dynamic_entry = entry_z * vol_ratio

    return dynamic_z, dynamic_entry
```

**练习 5 参考答案**：

配对交易的主要风险：

1. **协整关系断裂**：这是最大的风险。由于公司基本面变化（并购、业务转型等），原本的协整关系可能永久消失。价差可能不再回归。

2. **模型风险**：对冲比率估计不准确，导致交易不是真正的市场中性。特别是在使用静态 OLS 估计时，对冲比率可能随时间变化。

3. **执行风险**：需要同时交易两只股票，如果一只股票停牌或涨跌停，可能导致单边暴露。

4. **融资成本**：做空需要借券，借券成本可能很高，特别是对于难以借到的股票。

5. **极端行情风险**：在市场危机时，原本相关的资产可能同时下跌，价差可能极端扩大。

**监控和管理方法**：

1. **定期重新检验协整关系**：每周或每月重新运行协整检验，如果关系不再显著则停止交易
2. **使用动态对冲比率**：使用 Kalman Filter 或滚动窗口定期更新对冲比率
3. **设置止损**：对每笔交易设置最大亏损（如价差扩大到 4 个标准差时止损）
4. **分散化**：同时运行多对配对交易，降低单对风险
5. **监控基本面**：关注两只股票的基本面变化，及时调整

---

## 6.5 因子投资

因子投资是量化投资中最重要的范式之一，其核心思想是：**资产的收益可以被少数系统性风险因子所解释**。通过识别和暴露于这些因子，投资者可以获得超额收益。

### 6.5.1 因子模型理论

#### CAPM 模型

**资本资产定价模型（Capital Asset Pricing Model, CAPM）** 由 Sharpe (1964)、Lintner (1965) 和 Mossin (1966) 独立提出，是现代金融理论的基石。

**公式推导**：

CAPM 基于以下假设：
1. 投资者是理性的、风险厌恶的
2. 市场是完全有效的（无交易成本、无税收、信息完全对称）
3. 投资者可以按无风险利率无限借贷
4. 所有投资者具有相同的投资期限和预期

**推导过程**：

考虑一个投资组合，包含比例 $w$ 的风险资产 $i$ 和比例 $(1-w)$ 的市场组合 $M$。

组合的期望收益和风险：

$$
E[R_p] = w E[R_i] + (1-w) E[R_M]
$$

$$
\sigma_p^2 = w^2 \sigma_i^2 + (1-w)^2 \sigma_M^2 + 2w(1-w) \sigma_{iM}
$$

在市场均衡时，所有投资者持有的风险资产组合就是市场组合。因此，市场组合是**均值-方差有效**的。

对 $w$ 求导，在 $w = 0$ 处（即市场组合处）：

$$
\frac{\partial E[R_p]}{\partial w}\bigg|_{w=0} = E[R_i] - E[R_M]
$$

$$
\frac{\partial \sigma_p}{\partial w}\bigg|_{w=0} = \frac{\sigma_{iM} - \sigma_M^2}{\sigma_M}
$$

**Sharpe Ratio（市场组合的）**：

$$
\text{SR}_M = \frac{E[R_M] - R_f}{\sigma_M}
$$

在均衡时，所有资产在市场组合处的边际 Sharpe Ratio 必须等于市场组合的 Sharpe Ratio：

$$
\frac{E[R_i] - E[R_M]}{(\sigma_{iM} - \sigma_M^2) / \sigma_M} = \frac{E[R_M] - R_f}{\sigma_M}
$$

化简得：

$$
E[R_i] - E[R_M] = \frac{\sigma_{iM} - \sigma_M^2}{\sigma_M^2} (E[R_M] - R_f)
$$

$$
E[R_i] = R_f + \frac{\sigma_{iM}}{\sigma_M^2} (E[R_M] - R_f)
$$

定义 $\beta_i = \frac{\sigma_{iM}}{\sigma_M^2} = \frac{\text{Cov}(R_i, R_M)}{\text{Var}(R_M)}$，得到 **CAPM 公式**：

$$
\boxed{E[R_i] = R_f + \beta_i (E[R_M] - R_f)}
$$

**直观解释**：
- $R_f$：无风险利率（时间价值补偿）
- $\beta_i (E[R_M] - R_f)$：风险溢价（承担系统性风险的补偿）
- $\beta_i$：资产 $i$ 对市场风险的敏感度
  - $\beta = 1$：与市场同步波动
  - $\beta > 1$：比市场更波动（进攻型）
  - $\beta < 1$：比市场更平稳（防御型）
  - $\beta < 0$：与市场反向波动

#### Beta 计算

**回归法**：

$$
R_{i,t} - R_{f,t} = \alpha_i + \beta_i (R_{M,t} - R_{f,t}) + \epsilon_{i,t}
$$

通过 OLS 回归估计 $\beta_i$：

$$
\hat{\beta}_i = \frac{\sum_{t=1}^{T} (R_{i,t} - \bar{R}_i)(R_{M,t} - \bar{R}_M)}{\sum_{t=1}^{T} (R_{M,t} - \bar{R}_M)^2}
$$

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class CAPMModel:
    """CAPM 模型"""

    def __init__(self):
        self.alpha = None
        self.beta = None
        self.r_squared = None

    def estimate_beta(self, stock_returns, market_returns, risk_free=0.03/252):
        """
        估计 CAPM 的 Alpha 和 Beta

        参数:
            stock_returns: pd.Series, 股票超额收益率
            market_returns: pd.Series, 市场超额收益率
            risk_free: 日无风险利率
        返回:
            OLS 回归结果
        """
        # 计算超额收益
        excess_stock = stock_returns - risk_free
        excess_market = market_returns - risk_free

        # OLS 回归
        X = add_constant(excess_market)
        model = OLS(excess_stock, X).fit()

        self.alpha = model.params.iloc[0]
        self.beta = model.params.iloc[1]
        self.r_squared = model.rsquared

        print(f"\n{'='*50}")
        print("CAPM 回归结果")
        print(f"{'='*50}")
        print(f"Alpha (日):     {self.alpha:.6f}")
        print(f"Alpha (年化):   {self.alpha * 252:.4f}")
        print(f"Beta:           {self.beta:.4f}")
        print(f"R-squared:     {self.r_squared:.4f}")
        print(f"\n解释:")
        if self.beta > 1:
            print(f"  Beta > 1: 该股票比市场更波动（进攻型）")
        elif self.beta < 1:
            print(f"  Beta < 1: 该股票比市场更平稳（防御型）")

        return model

    def security_market_line(self, model, stock_returns, market_returns,
                               risk_free=0.03/252):
        """绘制证券市场线（SML）"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：散点图 + 回归线
        ax1 = axes[0]
        excess_stock = stock_returns - risk_free
        excess_market = market_returns - risk_free

        ax1.scatter(excess_market, excess_stock, alpha=0.3, s=10)
        x_range = np.linspace(excess_market.min(), excess_market.max(), 100)
        y_pred = self.alpha + self.beta * x_range
        ax1.plot(x_range, y_pred, 'r-', linewidth=2,
                 label=f'$\\alpha$={self.alpha:.4f}, $\\beta$={self.beta:.2f}')
        ax1.axhline(y=0, color='black', linewidth=0.5)
        ax1.axvline(x=0, color='black', linewidth=0.5)
        ax1.set_xlabel('市场超额收益')
        ax1.set_ylabel('股票超额收益')
        ax1.set_title('CAPM 回归')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 右图：证券市场线
        ax2 = axes[1]
        betas = np.linspace(0, 2, 100)
        expected_returns = risk_free * 252 + betas * (market_returns.mean() * 252 - risk_free * 252)

        ax2.plot(betas, expected_returns * 100, 'b-', linewidth=2,
                 label='SML (证券市场线)')
        ax2.scatter([self.beta], [(self.alpha + self.beta * (market_returns.mean() - risk_free)) * 252 * 100],
                    color='red', s=100, zorder=5, label='该股票')

        ax2.set_xlabel('Beta')
        ax2.set_ylabel('期望年化收益率 (%)')
        ax2.set_title('证券市场线 (SML)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    ticker = yf.Ticker('AAPL')
    market = yf.Ticker('SPY')  # S&P 500 ETF

    df_stock = ticker.history(start='2020-01-01', end='2024-12-31')
    df_market = market.history(start='2020-01-01', end='2024-12-31')

    stock_returns = df_stock['Close'].pct_change().dropna()
    market_returns = df_market['Close'].pct_change().dropna()

    # 对齐
    common_idx = stock_returns.index.intersection(market_returns.index)
    stock_returns = stock_returns.loc[common_idx]
    market_returns = market_returns.loc[common_idx]

    # CAPM 分析
    capm = CAPMModel()
    model = capm.estimate_beta(stock_returns, market_returns)

    fig = capm.security_market_line(model, stock_returns, market_returns)
    plt.savefig('capm_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
```

#### Fama-French 三因子模型

**Fama-French 三因子模型** 由 Eugene Fama 和 Kenneth French 于1992年提出，在 CAPM 的基础上增加了两个因子。

**公式**：

$$
E[R_i] = R_f + \beta_{i,M} (E[R_M] - R_f) + \beta_{i,SMB} \cdot E[\text{SMB}] + \beta_{i,HML} \cdot E[\text{HML}]
$$

其中：
- $R_M - R_f$：市场超额收益（Market Risk Premium）
- **SMB（Small Minus Big）**：小市值股票组合减去大市值股票组合的收益
- **HML（High Minus Low）**：高账面市值比（价值股）组合减去低账面市值比（成长股）组合的收益

**因子构造方法**：

**SMB 因子**：
1. 按市值中位数将股票分为大（B）和小（S）两组
2. SMB = (小市值组合收益) - (大市值组合收益)

**HML 因子**：
1. 按账面市值比将股票分为高（H）、中（M）、低（L）三组（30%/40%/30% 分位点）
2. HML = (高 B/M 组合收益) - (低 B/M 组合收益)

**2x2 分组**：

```
         | 低 B/M (成长) | 高 B/M (价值)
---------|---------------|---------------
小市值 S |   S/L         |   S/H
大市值 B |   B/L         |   B/H

SMB = (S/L + S/H)/2 - (B/L + B/H)/2
HML = (S/H + B/H)/2 - (S/L + B/L)/2
```

#### Python 实现

```python
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant


class FamaFrench3Factor:
    """Fama-French 三因子模型"""

    def __init__(self):
        self.coefficients = None

    def construct_factors(self, returns_df, market_cap_df, bm_ratio_df):
        """
        构造 SMB 和 HML 因子

        参数:
            returns_df: DataFrame, 股票收益率 (T x N)
            market_cap_df: DataFrame, 市值 (T x N)
            bm_ratio_df: DataFrame, 账面市值比 (T x N)
        返回:
            DataFrame 包含 Rm-Rf, SMB, HML
        """
        factors = pd.DataFrame(index=returns_df.index)

        for date in returns_df.index:
            if date not in market_cap_df.index or date not in bm_ratio_df.index:
                continue

            # 获取当日数据
            ret = returns_df.loc[date].dropna()
            mc = market_cap_df.loc[date].dropna()
            bm = bm_ratio_df.loc[date].dropna()

            # 取交集
            common = ret.index.intersection(mc.index).intersection(bm.index)
            if len(common) < 10:
                continue

            ret = ret[common]
            mc = mc[common]
            bm = bm[common]

            # 按市值分组
            mc_median = mc.median()
            small = mc[mc <= mc_median].index
            big = mc[mc > mc_median].index

            # 按 B/M 分组
            bm_30 = bm.quantile(0.3)
            bm_70 = bm.quantile(0.7)
            low_bm = bm[bm <= bm_30].index
            high_bm = bm[bm >= bm_70].index

            # 计算组合收益
            def portfolio_return(stocks):
                return ret[ret.index.intersection(stocks)].mean()

            SL = portfolio_return(small.intersection(low_bm))
            SH = portfolio_return(small.intersection(high_bm))
            BL = portfolio_return(big.intersection(low_bm))
            BH = portfolio_return(big.intersection(high_bm))

            # SMB 和 HML
            smb = (SL + SH) / 2 - (BL + BH) / 2
            hml = (SH + BH) / 2 - (SL + BL) / 2

            factors.loc[date, 'SMB'] = smb
            factors.loc[date, 'HML'] = hml

        return factors

    def estimate_model(self, stock_returns, market_excess, smb, hml,
                        risk_free=0.03/252):
        """
        估计三因子模型

        参数:
            stock_returns: 股票收益率序列
            market_excess: 市场超额收益序列
            smb: SMB 因子序列
            hml: HML 因子序列
            risk_free: 无风险利率
        """
        excess_stock = stock_returns - risk_free

        X = add_constant(pd.DataFrame({
            'Mkt-RF': market_excess,
            'SMB': smb,
            'HML': hml
        }))

        model = OLS(excess_stock, X).fit()

        self.coefficients = model.params

        print(f"\n{'='*50}")
        print("Fama-French 三因子模型回归结果")
        print(f"{'='*50}")
        print(f"Alpha (年化): {model.params.iloc[0] * 252:.4f}")
        print(f"Beta_Mkt:     {model.params.iloc[1]:.4f}")
        print(f"Beta_SMB:     {model.params.iloc[2]:.4f}")
        print(f"Beta_HML:     {model.params.iloc[3]:.4f}")
        print(f"R-squared:    {model.rsquared:.4f}")
        print(f"Adj R-squared:{model.rsquared_adj:.4f}")

        return model


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 使用 Kenneth French 数据库的因子数据
    # 实际应用中，可以从以下地址下载：
    # https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

    # 这里用模拟数据演示
    np.random.seed(42)
    n_days = 252 * 5  # 5年

    dates = pd.date_range('2020-01-01', periods=n_days, freq='B')
    market_excess = pd.Series(np.random.normal(0.0004, 0.01, n_days), index=dates)
    smb = pd.Series(np.random.normal(0.0002, 0.008, n_days), index=dates)
    hml = pd.Series(np.random.normal(0.0001, 0.006, n_days), index=dates)

    # 模拟股票收益
    stock_returns = pd.Series(
        0.03/252 + 1.2 * market_excess + 0.3 * smb + 0.1 * hml +
        np.random.normal(0, 0.015, n_days),
        index=dates
    )

    ff3 = FamaFrench3Factor()
    model = ff3.estimate_model(stock_returns, market_excess, smb, hml)
```

#### 多因子模型

现代量化投资通常使用包含多个因子的模型。

**一般多因子模型**：

$$
R_{i,t} = \alpha_i + \sum_{k=1}^{K} \beta_{ik} F_{k,t} + \epsilon_{i,t}
$$

其中 $F_{k,t}$ 为第 $k$ 个因子在第 $t$ 期的收益。

**常用因子类别**：

| 因子类别 | 代表因子 | 经济逻辑 |
|----------|----------|----------|
| 价值 | B/M, EP, CF/P | 价值股被低估，长期收益更高 |
| 动量 | 过去6-12月收益 | 趋势延续，行为金融学解释 |
| 质量 | ROE, 毛利率, 盈利稳定性 | 高质量公司更持久 |
| 低波动 | 历史波动率, Beta | 低波动股票风险调整收益更高 |
| 规模 | 市值 | 小市值股票有规模溢价 |
| 成长 | 营收增长, 利润增长 | 高成长公司有增长溢价 |
| 流动性 | 换手率, Amihud 非流动性 | 低流动性股票需要流动性溢价 |

##### 因子 IC 分析

**IC（Information Coefficient，信息系数）** 衡量因子值与未来收益之间的相关性。

$$
\text{IC}_t = \text{Corr}(f_t, R_{t+\tau})
$$

其中 $f_t$ 为时刻 $t$ 的因子值，$R_{t+\tau}$ 为时刻 $t+\tau$ 的收益率，$\tau$ 为预测窗口。

**IC 的评估指标**：
- **IC 均值**：$\overline{\text{IC}} = \frac{1}{T} \sum_{t=1}^{T} \text{IC}_t$（越大越好）
- **IC 标准差**：$\sigma_{\text{IC}} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} (\text{IC}_t - \overline{\text{IC}})^2}$
- **ICIR（IC 信息比率）**：$\text{ICIR} = \frac{\overline{\text{IC}}}{\sigma_{\text{IC}}}$（衡量因子的稳定性）
- **IC > 0 的比例**：正 IC 的月份占比

**经验标准**：
- 优秀因子：$|\overline{\text{IC}}| > 0.03$，ICIR > 0.5
- 良好因子：$|\overline{\text{IC}}| > 0.02$，ICIR > 0.3
- 一般因子：$|\overline{\text{IC}}| > 0.01$

##### 因子分层回测

**分层回测（Quantile Portfolio Analysis）** 是评估因子有效性的标准方法。

**步骤**：
1. 每期按因子值将股票分为 $N$ 组（通常 5 组或 10 组）
2. 计算每组的平均收益
3. 比较多空组合（最高组 - 最低组）的收益

**数学表达**：

设第 $t$ 期将股票按因子值排序后分为 $Q_1, Q_2, \ldots, Q_N$（$Q_1$ 为最低组，$Q_N$ 为最高组）：

$$
R_{Q_j,t} = \frac{1}{n_j} \sum_{i \in Q_j} R_{i,t}
$$

多空组合收益：

$$
R_{\text{LS},t} = R_{Q_N,t} - R_{Q_1,t}
$$

##### 因子正交化

当多个因子之间存在相关性时，需要进行**正交化**以消除多重共线性。

**正交化方法**：

1. **施密特正交化（Gram-Schmidt）**：按重要性顺序依次正交化
2. **对称正交化**：对所有因子同时正交化
3. **回归残差法**：用因子对其他因子做回归，取残差

**回归残差法**：

$$
F_k^{\perp} = F_k - \sum_{j \neq k} \hat{\beta}_{kj} F_j
$$

#### Python 完整实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class MultiFactorModel:
    """多因子模型"""

    def __init__(self):
        self.factors = {}
        self.factor_returns = {}

    def calculate_momentum(self, prices, lookback=252):
        """
        计算动量因子

        参数:
            prices: DataFrame (T x N), 各股票价格
            lookback: 回看期（默认252天=1年）
        返回:
            DataFrame, 动量因子值
        """
        momentum = prices.pct_change(lookback)
        return momentum

    def calculate_volatility(self, prices, lookback=20):
        """计算波动率因子（取负，低波动为正）"""
        returns = prices.pct_change()
        vol = returns.rolling(window=lookback).std()
        return -vol  # 取负，使得低波动股票因子值高

    def calculate_value(self, prices, earnings=None):
        """
        计算价值因子（简化版：使用 EP 比率）

        实际中应使用 B/M、EP、CF/P 等
        """
        if earnings is None:
            # 简化：使用价格倒数作为代理
            return 1 / prices
        else:
            return earnings / prices

    def calculate_turnover(self, volumes, prices, lookback=20):
        """计算换手率因子"""
        turnover = volumes / prices
        return -turnover  # 取负，低换手率为正

    def analyze_ic(self, factor_values, forward_returns):
        """
        因子 IC 分析

        参数:
            factor_values: DataFrame (T x N), 因子值
            forward_returns: DataFrame (T x N), 未来收益率
        返回:
            DataFrame, IC 时间序列
        """
        # 逐截面计算相关系数
        ic_series = []
        dates = []

        for date in factor_values.index:
            if date in forward_returns.index:
                f = factor_values.loc[date].dropna()
                r = forward_returns.loc[date].dropna()
                common = f.index.intersection(r.index)

                if len(common) > 10:
                    ic, _ = stats.spearmanr(f[common], r[common])
                    ic_series.append(ic)
                    dates.append(date)

        ic_df = pd.DataFrame({
            'date': dates,
            'IC': ic_series
        }, index=dates)

        # 统计指标
        ic_mean = ic_df['IC'].mean()
        ic_std = ic_df['IC'].std()
        icir = ic_mean / ic_std if ic_std > 0 else 0
        ic_positive_ratio = (ic_df['IC'] > 0).mean()

        print(f"\n{'='*50}")
        print("因子 IC 分析结果")
        print(f"{'='*50}")
        print(f"IC 均值:          {ic_mean:.4f}")
        print(f"IC 标准差:        {ic_std:.4f}")
        print(f"ICIR:             {icir:.4f}")
        print(f"IC > 0 比例:      {ic_positive_ratio:.2%}")

        return ic_df

    def quantile_backtest(self, factor_values, forward_returns, n_quantiles=5):
        """
        因子分层回测

        参数:
            factor_values: DataFrame, 因子值
            forward_returns: DataFrame, 未来收益率
            n_quantiles: 分组数量
        返回:
            DataFrame, 各组累计收益
        """
        quantile_returns = {i: [] for i in range(1, n_quantiles + 1)}
        long_short = []

        for date in factor_values.index:
            if date not in forward_returns.index:
                continue

            f = factor_values.loc[date].dropna()
            r = forward_returns.loc[date].dropna()
            common = f.index.intersection(r.index)

            if len(common) < n_quantiles * 5:
                continue

            f_common = f[common]
            r_common = r[common]

            # 分组
            quantiles = pd.qcut(f_common, n_quantiles, labels=False, duplicates='drop')

            for q in range(n_quantiles):
                mask = quantiles == q
                if mask.sum() > 0:
                    quantile_returns[q + 1].append(r_common[mask].mean())

            # 多空组合
            q_low = quantiles == 0
            q_high = quantiles == (n_quantiles - 1)
            if q_low.sum() > 0 and q_high.sum() > 0:
                long_short.append(r_common[q_high].mean() - r_common[q_low].mean())

        # 构建结果
        result = pd.DataFrame(quantile_returns, index=factor_values.index[:len(quantile_returns[1])])
        result['Long-Short'] = long_short
        result = result.cumsum()

        return result

    def orthogonalize_factors(self, factor_df, method='symmetric'):
        """
        因子正交化

        参数:
            factor_df: DataFrame (T x K), K 个因子
            method: 'symmetric' 或 'sequential'
        返回:
            DataFrame, 正交化后的因子
        """
        if method == 'symmetric':
            # 对称正交化：使用 PCA
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            scaled = scaler.fit_transform(factor_df.dropna())

            pca = PCA(n_components=len(factor_df.columns))
            pca.fit(scaled)

            # 旋转回原始空间
            orthogonal = pca.transform(scaled)
            orthogonal_df = pd.DataFrame(
                orthogonal,
                index=factor_df.dropna().index,
                columns=[f'{col}_orth' for col in factor_df.columns]
            )
            return orthogonal_df

        elif method == 'sequential':
            # 顺序正交化：第一个因子不变，后续因子对前面因子回归取残差
            result = factor_df.copy()
            for i in range(1, len(factor_df.columns)):
                y = result.iloc[:, i]
                X = result.iloc[:, :i]
                X = add_constant(X)
                model = OLS(y, X).fit()
                result.iloc[:, i] = model.resid
            return result

        else:
            raise ValueError(f"未知方法: {method}")


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取多只股票数据
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
                'JPM', 'BAC', 'GS', 'WFC', 'JNJ', 'PG', 'KO', 'XOM']

    prices = {}
    for symbol in symbols:
        try:
            t = yf.Ticker(symbol)
            df = t.history(start='2019-01-01', end='2024-12-31')
            prices[symbol] = df['Close']
        except:
            pass

    prices_df = pd.DataFrame(prices).dropna()

    # 计算因子
    model = MultiFactorModel()
    momentum = model.calculate_momentum(prices_df, lookback=252)
    volatility = model.calculate_volatility(prices_df, lookback=20)

    # 计算未来收益（1个月）
    forward_returns = prices_df.pct_change(21).shift(-21)

    # IC 分析
    print("\n--- 动量因子 IC ---")
    mom_ic = model.analyze_ic(momentum, forward_returns)

    print("\n--- 波动率因子 IC ---")
    vol_ic = model.analyze_ic(volatility, forward_returns)

    # 分层回测
    print("\n--- 动量因子分层回测 ---")
    quantile_result = model.quantile_backtest(momentum, forward_returns, n_quantiles=5)

    # 绘制分层回测结果
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in quantile_result.columns:
        ax.plot(quantile_result.index, quantile_result[col], label=col)
    ax.set_title('动量因子分层回测（累计收益）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('factor_quantile_backtest.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.5.2 因子组合构建

获得多个有效因子后，需要将它们组合起来生成最终的交易信号。

#### 等权组合

最简单的方法：对每个因子的 Z-Score 等权相加。

$$
\text{Score}_i = \sum_{k=1}^{K} Z_{ik}
$$

其中 $Z_{ik}$ 是股票 $i$ 在因子 $k$ 上的标准化得分。

#### IC 加权组合

根据每个因子的 IC 均值进行加权：

$$
\text{Score}_i = \sum_{k=1}^{K} \overline{\text{IC}}_k \cdot Z_{ik}
$$

IC 越高的因子权重越大。

#### 最大化夏普比率组合

通过优化找到使组合夏普比率最大的权重：

$$
\mathbf{w}^* = \arg\max_{\mathbf{w}} \frac{\mathbf{w}' \boldsymbol{\mu}}{\sqrt{\mathbf{w}' \boldsymbol{\Sigma} \mathbf{w}}}
$$

其中 $\boldsymbol{\mu}$ 是各因子组合的期望收益向量，$\boldsymbol{\Sigma}$ 是协方差矩阵。

解为：

$$
\mathbf{w}^* \propto \boldsymbol{\Sigma}^{-1} \boldsymbol{\mu}
$$

#### Python 实现

```python
class FactorCombiner:
    """因子组合构建"""

    def __init__(self):
        pass

    @staticmethod
    def equal_weight(factor_scores):
        """等权组合"""
        return factor_scores.mean(axis=1)

    @staticmethod
    def ic_weighted(factor_scores, ic_means):
        """IC 加权组合"""
        weights = np.array(ic_means)
        weights = weights / weights.sum()  # 归一化
        return factor_scores.values @ weights

    @staticmethod
    def max_sharpe_weight(factor_returns, risk_free=0.03/252):
        """
        最大化夏普比率组合

        参数:
            factor_returns: DataFrame (T x K), 各因子组合的收益序列
            risk_free: 无风险利率
        返回:
            ndarray, 最优权重
        """
        mu = factor_returns.mean().values
        cov = factor_returns.cov().values

        excess_mu = mu - risk_free

        # 逆方差加权
        try:
            inv_cov = np.linalg.inv(cov)
            weights = inv_cov @ excess_mu
            weights = weights / weights.sum()  # 归一化
        except np.linalg.LinAlgError:
            # 如果协方差矩阵不可逆，使用伪逆
            weights = np.ones(len(mu)) / len(mu)

        return weights


# 运行示例
if __name__ == "__main__":
    # 假设有3个因子的 Z-Score
    np.random.seed(42)
    n_stocks = 100
    n_days = 252

    factor_z1 = np.random.normal(0, 1, (n_days, n_stocks))
    factor_z2 = np.random.normal(0, 1, (n_days, n_stocks))
    factor_z3 = np.random.normal(0, 1, (n_days, n_stocks))

    factor_scores = pd.DataFrame({
        'momentum': factor_z1.flatten(),
        'value': factor_z2.flatten(),
        'low_vol': factor_z3.flatten()
    })

    # IC 加权
    ic_means = [0.03, 0.02, 0.015]
    combiner = FactorCombiner()

    # 等权
    equal_score = combiner.equal_weight(factor_scores)
    print(f"等权组合得分范围: [{equal_score.min():.2f}, {equal_score.max():.2f}]")

    # IC 加权
    ic_score = combiner.ic_weighted(factor_scores, ic_means)
    print(f"IC加权组合得分范围: [{ic_score.min():.2f}, {ic_score.max():.2f}]")
```

### 6.5.3 练习题

**练习 1**：推导 CAPM 的 Security Market Line（SML），并解释为什么所有资产都应该落在 SML 上。如果某资产在 SML 上方，说明什么？

**练习 2**：使用 Python 获取至少 20 只股票的数据，构造动量因子和波动率因子，进行 IC 分析和分层回测，评估因子的有效性。

**练习 3**：解释 Fama-French 三因子模型中 SMB 和 HML 因子的经济含义。为什么小市值股票和价值股会有超额收益？

**练习 4**：实现一个完整的多因子选股策略，包括：
- 因子计算（动量、价值、波动率）
- 因子标准化
- 因子正交化
- 因子组合（IC 加权）
- 每月调仓
- 回测

**练习 5**：讨论因子衰减（Factor Decay）现象。为什么很多公开发现的因子在发表后效果会下降？如何缓解这一问题？

### 6.5.4 练习题参考答案

**练习 1 参考答案**：

SML 的推导：

从 CAPM 公式 $E[R_i] = R_f + \beta_i (E[R_M] - R_f)$，以 $\beta$ 为横轴、$E[R]$ 为纵轴，这是一条直线：
- 截距：$R_f$（当 $\beta = 0$ 时）
- 斜率：$E[R_M] - R_f$（市场风险溢价）

所有资产都应该落在 SML 上，因为在市场均衡中，CAPM 定价是公平的。

如果某资产在 SML 上方（即 $E[R_i] > R_f + \beta_i (E[R_M] - R_f)$），说明该资产被**低估**，提供了超过其风险水平的超额收益（正 Alpha）。投资者应该买入该资产。

如果某资产在 SML 下方，说明该资产被**高估**，应该卖出。

**练习 2 参考答案**：

```python
import yfinance as yf
import pandas as pd
import numpy as np
from scipy import stats

# 获取数据
symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
           'JPM', 'BAC', 'GS', 'WFC', 'JNJ', 'PG', 'KO', 'XOM',
           'CVX', 'PFE', 'UNH', 'HD', 'DIS']

prices = {}
for s in symbols:
    try:
        t = yf.Ticker(s)
        df = t.history(start='2019-01-01', end='2024-12-31')
        prices[s] = df['Close']
    except:
        pass

prices_df = pd.DataFrame(prices).dropna()

# 计算因子
returns = prices_df.pct_change()
momentum = prices_df.pct_change(252)  # 12个月动量
volatility = -returns.rolling(20).std()  # 低波动因子

# 未来收益
forward_returns = prices_df.pct_change(21).shift(-21)

# IC 分析
model = MultiFactorModel()
print("--- 动量因子 ---")
mom_ic = model.analyze_ic(momentum, forward_returns)

print("\n--- 波动率因子 ---")
vol_ic = model.analyze_ic(volatility, forward_returns)

# 分层回测
quantile_result = model.quantile_backtest(momentum, forward_returns, n_quantiles=5)
```

**练习 3 参考答案**：

**SMB 因子的经济含义**：

小市值股票的超额收益（规模溢价）可能有以下解释：
1. **风险补偿**：小市值公司面临更高的经营风险、信息不对称和流动性风险，投资者要求更高的风险补偿
2. **被忽视效应**：小市值股票被分析师和机构投资者覆盖较少，定价效率较低
3. **行为偏差**：投资者倾向于购买知名大公司股票，忽视小公司

**HML 因子的经济含义**：

价值股（高 B/M）的超额收益可能有以下解释：
1. **风险补偿**：价值股通常是陷入困境的公司，面临更高的破产风险和财务困境风险
2. **过度反应**：投资者对坏消息过度反应，导致价值股被低估
3. **均值回归**：极端估值倾向于回归，低估值股票有更大的上涨空间

**练习 4 参考答案**：

```python
class MultiFactorStrategy:
    """完整的多因子选股策略"""

    def __init__(self, symbols, rebalance_freq='M'):
        self.symbols = symbols
        self.rebalance_freq = rebalance_freq

    def run_backtest(self, start='2019-01-01', end='2024-12-31',
                     top_n=10, ic_weights=None):
        """运行回测"""
        # 获取数据
        prices_df = self._fetch_data(start, end)
        returns = prices_df.pct_change()

        # 计算因子
        momentum = prices_df.pct_change(252)
        volatility = -returns.rolling(20).std()
        value = 1 / prices_df  # 简化版价值因子

        # 因子标准化（截面标准化）
        factors = pd.DataFrame({
            'momentum': momentum,
            'volatility': volatility,
            'value': value
        })

        # 每月调仓
        portfolio_returns = []

        for date in prices_df.index:
            if not self._should_rebalance(date):
                continue

            if date not in factors.index:
                continue

            # 获取当前因子值
            current_factors = factors.loc[date].dropna()
            if len(current_factors) < top_n * 2:
                continue

            # 标准化
            z_scores = (current_factors - current_factors.mean()) / current_factors.std()

            # 组合得分
            if ic_weights is not None:
                score = sum(w * z_scores[f] for f, w in zip(
                    ['momentum', 'volatility', 'value'], ic_weights))
            else:
                score = z_scores.mean(axis=1)

            # 选股
            top_stocks = score.nlargest(top_n).index

            # 持有到下个调仓日
            next_date = self._next_rebalance_date(date)
            if next_date is None or next_date not in returns.index:
                continue

            # 等权组合收益
            period_returns = returns.loc[date:next_date, top_stocks]
            if len(period_returns) > 0:
                port_ret = period_returns.mean(axis=1).sum()
                portfolio_returns.append({'date': date, 'return': port_ret})

        # 构建结果
        result_df = pd.DataFrame(portfolio_returns)
        if len(result_df) > 0:
            result_df['cum_return'] = (1 + result_df['return']).cumprod()

        return result_df

    def _fetch_data(self, start, end):
        """获取数据"""
        prices = {}
        for s in self.symbols:
            try:
                t = yf.Ticker(s)
                df = t.history(start=start, end=end)
                prices[s] = df['Close']
            except:
                pass
        return pd.DataFrame(prices).dropna()

    def _should_rebalance(self, date):
        """判断是否应该调仓"""
        if self.rebalance_freq == 'M':
            return date.day == 1
        elif self.rebalance_freq == 'Q':
            return date.month in [1, 4, 7, 10] and date.day == 1
        return False

    def _next_rebalance_date(self, date):
        """获取下一个调仓日"""
        if self.rebalance_freq == 'M':
            return date + pd.DateOffset(months=1, days=0)
        return None

# 运行
symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
           'JPM', 'BAC', 'GS', 'WFC', 'JNJ', 'PG', 'KO', 'XOM']
strategy = MultiFactorStrategy(symbols, rebalance_freq='M')
result = strategy.run_backtest(top_n=5, ic_weights=[0.03, 0.02, 0.015])
```

**练习 5 参考答案**：

**因子衰减的原因**：

1. **套利竞争**：因子被公开后，大量资金涌入，套利空间被压缩
2. **拥挤交易**：当太多人使用同一因子时，因子拥挤导致价格偏离基本面
3. **数据可得性**：随着数据越来越容易获取，信息优势消失
4. **市场结构变化**：市场参与者结构变化可能改变因子的有效性
5. **周期性**：某些因子具有周期性，在特定宏观经济环境下才有效

**缓解方法**：

1. **因子挖掘**：不断寻找新的、非标准的因子
2. **另类数据**：使用卫星图像、社交媒体、供应链数据等另类数据源
3. **因子组合**：将多个弱因子组合成强因子
4. **动态因子权重**：根据因子近期表现动态调整权重
5. **缩短调仓周期**：降低持仓时间，减少被其他投资者"抢跑"的风险
6. **交易成本控制**：关注因子的净收益（扣除成本后），而非毛收益

---

## 6.6 回测框架

回测是量化交易策略开发中**最关键也最容易出错**的环节。一个好的回测框架能够准确模拟策略在历史数据上的表现，为策略评估和优化提供可靠依据。

### 6.6.1 回测的核心原则

#### 避免前视偏差（Look-ahead Bias）

**前视偏差**是指在回测中使用了当时不可能获得的信息。这是回测中最常见也最致命的错误。

**常见的前视偏差来源**：

1. **使用未来数据**：例如使用当天收盘价在盘中产生信号
2. **参数优化使用全样本**：在全样本上优化参数，然后在同一样本上回测
3. **幸存者偏差**：使用当前存活的股票池，排除了已退市的股票
4. **数据发布延迟**：财务数据通常有发布延迟（如年报在季度结束后1-2个月才发布）

**数学表达**：

正确的信号生成应该满足：

$$
\text{Signal}_t = f(\mathcal{F}_t)
$$

其中 $\mathcal{F}_t$ 是时刻 $t$ 及之前的所有信息（信息集）。

前视偏差意味着：

$$
\text{Signal}_t = f(\mathcal{F}_{t+k}), \quad k > 0
$$

即使用了未来信息。

**避免方法**：
- 使用 `shift()` 确保信号基于历史数据
- 将数据分为样本内（训练）和样本外（测试）
- 使用 Walk-Forward 优化
- 考虑数据发布延迟

#### 避免幸存者偏差（Survivorship Bias）

**幸存者偏差**是指只使用当前仍然存在的公司/基金的数据进行回测，排除了已经失败退出的样本。

**影响**：

假设股票池中有 $N$ 只股票，其中 $M$ 只已退市。如果只使用存活的 $N-M$ 只股票回测：

$$
\hat{R}_{\text{biased}} = \frac{1}{N-M} \sum_{i \in \text{survivors}} R_i > \frac{1}{N} \sum_{i=1}^{N} R_i = \hat{R}_{\text{true}}
$$

因为退市股票通常是表现差的（亏损、破产），排除它们会高估策略收益。

**避免方法**：
- 使用包含退市公司的完整数据库
- 使用 CRSP、Compustat 等专业数据库
- 对已退市公司使用退市收益率

#### 交易成本建模

交易成本是影响策略实际表现的关键因素，回测中必须准确建模。

**交易成本构成**：

$$
C_{\text{total}} = C_{\text{commission}} + C_{\text{slippage}} + C_{\text{impact}} + C_{\text{borrowing}}
$$

1. **佣金（Commission）**：

$$
C_{\text{commission}} = \text{数量} \times \text{价格} \times r_c
$$

其中 $r_c$ 为佣金费率（通常 0.01%-0.1%）。

2. **滑点（Slippage）**：实际成交价与预期价格的差异

$$
C_{\text{slippage}} = |\text{预期价格} - \text{实际成交价}| \times \text{数量}
$$

滑点模型：
- 固定滑点：$s = k$（常数）
- 比例滑点：$s = k \times P$（与价格成正比）
- 波动率相关：$s = k \times \sigma \times P$

3. **市场冲击（Market Impact）**：大单对价格的影响

$$
\Delta P = \lambda \times \left(\frac{Q}{V}\right)^\alpha
$$

其中 $Q$ 为订单量，$V$ 为日均成交量，$\lambda$ 和 $\alpha$ 为参数（通常 $\alpha \approx 0.5-1.0$）。

4. **借券成本（Borrowing Cost）**：做空时的股票借贷费用

$$
C_{\text{borrow}} = \text{做空市值} \times r_b \times \frac{\text{持有天数}}{365}
$$

#### 保证金与杠杆

**保证金交易**允许使用借入资金放大收益（和亏损）。

**杠杆比率**：

$$
\text{Leverage} = \frac{\text{总资产}}{\text{自有资金}} = \frac{A}{E}
$$

**保证金要求**：

$$
\text{维持保证金} = \frac{\text{总资产} - \text{总负债}}{\text{总资产}} \geq m
$$

如果低于维持保证金要求，将触发**追加保证金（Margin Call）**。

**杠杆对收益的影响**：

$$
R_{\text{leveraged}} = L \times R_{\text{unleveraged}} - (L - 1) \times r_b
$$

其中 $L$ 为杠杆倍数，$r_b$ 为借贷利率。

### 6.6.2 使用 Backtrader 构建回测系统

**Backtrader** 是 Python 中最流行的回测框架之一。

#### Backtrader 框架介绍

Backtrader 的核心组件：

```
Cerebro (大脑/引擎)
├── Data Feed (数据源)
├── Strategy (策略)
│   ├── __init__() - 初始化
│   ├── next() - 每个bar调用
│   └── notify_order() - 订单通知
├── Broker (经纪商/模拟执行)
├── Analyzer (分析器)
└── Observer (观察器)
```

#### Python 完整回测示例

```python
import backtrader as bt
import backtrader.analyzers as btanalyzers
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class SMACrossStrategy(bt.Strategy):
    """SMA 交叉策略 - Backtrader 版"""

    params = (
        ('fast_period', 20),
        ('slow_period', 50),
    )

    def __init__(self):
        # 计算均线
        self.sma_fast = bt.indicators.SMA(
            self.data.close, period=self.params.fast_period)
        self.sma_slow = bt.indicators.SMA(
            self.data.close, period=self.params.slow_period)

        # 交叉信号
        self.crossover = bt.indicators.CrossOver(self.sma_fast, self.sma_slow)

        # 记录订单
        self.order = None

    def next(self):
        """每个 bar 调用"""
        # 如果有未完成订单，不操作
        if self.order:
            return

        # 交叉信号
        if self.crossover > 0:  # 金叉
            if not self.position:
                # 买入
                self.order = self.buy()
        elif self.crossover < 0:  # 死叉
            if self.position:
                # 卖出
                self.order = self.close()

    def notify_order(self, order):
        """订单状态通知"""
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status == order.Completed:
            if order.isbuy():
                self.log(f'买入执行: 价格={order.executed.price:.2f}, '
                        f'成本={order.executed.value:.2f}, '
                        f'佣金={order.executed.comm:.2f}')
            else:
                self.log(f'卖出执行: 价格={order.executed.price:.2f}, '
                        f'成本={order.executed.value:.2f}, '
                        f'佣金={order.executed.comm:.2f}')

        elif order.status == order.Canceled:
            self.log('订单取消')
        elif order.status == order.Margin:
            self.log('保证金不足')
        elif order.status == order.Rejected:
            self.log('订单拒绝')

        self.order = None

    def notify_trade(self, trade):
        """交易通知"""
        if trade.isclosed:
            self.log(f'交易完成: 毛利润={trade.pnl:.2f}, 净利润={trade.pnlcomm:.2f}')

    def log(self, txt, dt=None):
        """日志"""
        dt = dt or self.datas[0].datetime.date(0)
        print(f'{dt} {txt}')


class CommissionScheme(bt.CommInfoBase):
    """自定义佣金方案"""

    params = (
        ('commission', 0.001),  # 0.1%
        ('stocklike', True),
        ('commtype', bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size, price, pseudoexec):
        return abs(size) * price * self.p.commission


def run_backtrader_backtest():
    """运行 Backtrader 回测"""

    # 创建 Cerebro 引擎
    cerebro = bt.Cerebro()

    # 添加策略
    cerebro.addstrategy(SMACrossStrategy, fast_period=20, slow_period=50)

    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # 转换为 Backtrader 数据格式
    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open='Open',
        high='High',
        low='Low',
        close='Close',
        volume='Volume',
        openinterest=-1
    )

    cerebro.adddata(data)

    # 设置初始资金
    cerebro.broker.setcash(100000.0)

    # 设置佣金
    cerebro.broker.setcommission(commission=0.001)

    # 添加分析器
    cerebro.addanalyzer(btanalyzers.SharpeRatio, _name='sharpe',
                         riskfreerate=0.03, annualize=True)
    cerebro.addanalyzer(btanalyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(btanalyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(btanalyzers.Returns, _name='returns')

    # 运行回测
    print(f'初始资金: {cerebro.broker.getcash():.2f}')
    results = cerebro.run()
    strategy = results[0]

    print(f'最终资金: {cerebro.broker.getvalue():.2f}')

    # 打印分析结果
    print(f"\n{'='*50}")
    print("回测结果")
    print(f"{'='*50}")

    # 夏普比率
    sharpe = strategy.analyzers.sharpe.get_analysis()
    print(f"夏普比率: {sharpe.get('sharperatio', 'N/A')}")

    # 最大回撤
    drawdown = strategy.analyzers.drawdown.get_analysis()
    print(f"最大回撤: {drawdown.max.drawdown:.2%}")
    print(f"最大回撤持续期: {drawdown.max.len} 天")

    # 交易分析
    trades = strategy.analyzers.trades.get_analysis()
    print(f"总交易次数: {trades.get('total', {}).get('total', 0)}")
    print(f"盈利交易: {trades.get('won', {}).get('total', 0)}")
    print(f"亏损交易: {trades.get('lost', {}).get('total', 0)}")

    # 收益率
    returns = strategy.analyzers.returns.get_analysis()
    print(f"总收益率: {returns.get('rtot', 0):.2%}")
    print(f"年化收益率: {returns.get('rnorm100', 0):.2%}")

    # 绘制
    cerebro.plot(style='candlestick', barup='green', bardown='red')


if __name__ == "__main__":
    run_backtrader_backtest()
```

### 6.6.3 自建轻量回测框架

有时使用第三方框架过于笨重，我们需要一个轻量级的自定义回测框架。

#### 事件驱动架构

```
事件驱动回测框架架构:

MarketEvent (新数据到达)
    ↓
Strategy (计算信号)
    ↓
SignalEvent (生成信号)
    ↓
Portfolio (更新持仓)
    ↓
OrderEvent (生成订单)
    ↓
ExecutionHandler (模拟执行)
    ↓
FillEvent (成交回报)
    ↓
Portfolio (更新资金)
```

#### Python 完整实现

```python
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Optional
from enum import Enum
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 事件类 ====================

class EventType(Enum):
    MARKET = 'MARKET'
    SIGNAL = 'SIGNAL'
    ORDER = 'ORDER'
    FILL = 'FILL'


@dataclass
class Event:
    event_type: EventType
    timestamp: pd.Timestamp


@dataclass
class MarketEvent(Event):
    data: pd.DataFrame = None


@dataclass
class SignalEvent(Event):
    symbol: str = ''
    signal_type: int = 0  # 1=买入, -1=卖出, 0=持有
    strength: float = 1.0
    price: float = 0.0


@dataclass
class OrderEvent(Event):
    symbol: str = ''
    order_type: str = 'MARKET'  # MARKET, LIMIT, STOP
    direction: int = 0  # 1=买入, -1=卖出
    quantity: int = 0
    price: float = 0.0


@dataclass
class FillEvent(Event):
    symbol: str = ''
    direction: int = 0
    quantity: int = 0
    fill_price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0


# ==================== 数据源 ====================

class DataHandler(ABC):
    """数据源抽象基类"""

    @abstractmethod
    def get_latest_bars(self, symbol, n=1):
        pass

    @abstractmethod
    def update_bars(self):
        pass


class HistoricalDataHandler(DataHandler):
    """历史数据处理器"""

    def __init__(self, data: Dict[str, pd.DataFrame]):
        """
        参数:
            data: dict, {symbol: DataFrame}
        """
        self.data = data
        self.symbols = list(data.keys())
        self.current_idx = {s: 0 for s in self.symbols}
        self.bar_count = {s: len(data[s]) for s in self.symbols}

    def get_latest_bars(self, symbol, n=1):
        """获取最近 n 根 bar"""
        idx = self.current_idx[symbol]
        start = max(0, idx - n + 1)
        return self.data[symbol].iloc[start:idx + 1]

    def get_current_price(self, symbol):
        """获取当前价格"""
        idx = self.current_idx[symbol]
        return self.data[symbol].iloc[idx]['Close']

    def update_bars(self):
        """推进到下一个 bar"""
        for symbol in self.symbols:
            if self.current_idx[symbol] < self.bar_count[symbol] - 1:
                self.current_idx[symbol] += 1
                return True
        return False

    def get_current_date(self):
        """获取当前日期"""
        symbol = self.symbols[0]
        return self.data[symbol].iloc[self.current_idx[symbol]].name


# ==================== 策略 ====================

class Strategy(ABC):
    """策略抽象基类"""

    @abstractmethod
    def calculate_signals(self, event):
        pass


class SMACrossStrategyCustom(Strategy):
    """SMA 交叉策略"""

    def __init__(self, data_handler, fast_period=20, slow_period=50):
        self.data_handler = data_handler
        self.fast_period = fast_period
        self.slow_period = slow_period

    def calculate_signals(self, event):
        signals = []

        for symbol in self.data_handler.symbols:
            bars = self.data_handler.get_latest_bars(symbol, n=self.slow_period + 1)

            if len(bars) < self.slow_period:
                continue

            closes = bars['Close'].values
            sma_fast = np.mean(closes[-self.fast_period:])
            sma_slow = np.mean(closes[-self.slow_period:])

            if sma_fast > sma_slow:
                signal = SignalEvent(
                    event_type=EventType.SIGNAL,
                    timestamp=event.timestamp,
                    symbol=symbol,
                    signal_type=1,
                    price=closes[-1]
                )
            elif sma_fast < sma_slow:
                signal = SignalEvent(
                    event_type=EventType.SIGNAL,
                    timestamp=event.timestamp,
                    symbol=symbol,
                    signal_type=-1,
                    price=closes[-1]
                )
            else:
                signal = SignalEvent(
                    event_type=EventType.SIGNAL,
                    timestamp=event.timestamp,
                    symbol=symbol,
                    signal_type=0,
                    price=closes[-1]
                )

            signals.append(signal)

        return signals


# ==================== 投资组合 ====================

class Portfolio:
    """投资组合管理"""

    def __init__(self, data_handler, initial_capital=100000,
                 commission=0.001, slippage=0.0005):
        self.data_handler = data_handler
        self.initial_capital = initial_capital
        self.commission_rate = commission
        self.slippage_rate = slippage

        self.current_positions = {s: 0 for s in data_handler.symbols}
        self.current_holdings = {s: 0.0 for s in data_handler.symbols}
        self.cash = initial_capital
        self.equity_curve = []

    def update_signal(self, signal_event):
        """根据信号生成订单"""
        symbol = signal_event.symbol
        price = signal_event.price

        if signal_event.signal_type == 1 and self.current_positions[symbol] == 0:
            # 买入：使用全部可用资金的 90%
            buy_value = self.cash * 0.9
            quantity = int(buy_value / price)
            if quantity > 0:
                return OrderEvent(
                    event_type=EventType.ORDER,
                    timestamp=signal_event.timestamp,
                    symbol=symbol,
                    direction=1,
                    quantity=quantity,
                    price=price
                )

        elif signal_event.signal_type == -1 and self.current_positions[symbol] > 0:
            # 卖出：卖出全部持仓
            return OrderEvent(
                event_type=EventType.ORDER,
                timestamp=signal_event.timestamp,
                symbol=symbol,
                direction=-1,
                quantity=self.current_positions[symbol],
                price=price
            )

        return None

    def update_fill(self, fill_event):
        """处理成交"""
        symbol = fill_event.symbol
        direction = fill_event.direction
        quantity = fill_event.quantity
        fill_price = fill_event.fill_price
        total_cost = fill_event.commission + fill_event.slippage

        if direction == 1:  # 买入
            self.current_positions[symbol] += quantity
            self.current_holdings[symbol] += quantity * fill_price
            self.cash -= (quantity * fill_price + total_cost)
        elif direction == -1:  # 卖出
            self.current_positions[symbol] -= quantity
            self.current_holdings[symbol] -= quantity * fill_price
            self.cash += (quantity * fill_price - total_cost)

    def update_portfolio_value(self):
        """更新组合总价值"""
        total_value = self.cash
        for symbol in self.data_handler.symbols:
            if self.current_positions[symbol] > 0:
                price = self.data_handler.get_current_price(symbol)
                total_value += self.current_positions[symbol] * price

        self.equity_curve.append({
            'date': self.data_handler.get_current_date(),
            'total_value': total_value,
            'cash': self.cash,
            'positions_value': total_value - self.cash
        })

        return total_value


# ==================== 执行引擎 ====================

class ExecutionHandler:
    """模拟执行引擎"""

    def __init__(self, commission_rate=0.001, slippage_rate=0.0005):
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate

    def execute_order(self, order_event):
        """模拟执行订单"""
        symbol = order_event.symbol
        direction = order_event.direction
        quantity = order_event.quantity
        price = order_event.price

        # 模拟滑点
        if direction == 1:
            fill_price = price * (1 + self.slippage_rate)
        else:
            fill_price = price * (1 - self.slippage_rate)

        # 计算佣金
        trade_value = fill_price * quantity
        commission = trade_value * self.commission_rate
        slippage_cost = abs(fill_price - price) * quantity

        return FillEvent(
            event_type=EventType.FILL,
            timestamp=order_event.timestamp,
            symbol=symbol,
            direction=direction,
            quantity=quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=slippage_cost
        )


# ==================== 回测引擎 ====================

class BacktestEngine:
    """事件驱动回测引擎"""

    def __init__(self, data_handler, strategy, portfolio, execution_handler):
        self.data_handler = data_handler
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution_handler = execution_handler
        self.events = []

    def run(self):
        """运行回测"""
        print("开始回测...")
        print(f"初始资金: {self.portfolio.initial_capital:,.2f}")

        n_bars = self.data_handler.bar_count[self.data_handler.symbols[0]]

        for i in range(n_bars):
            # 1. 市场事件
            market_event = MarketEvent(
                event_type=EventType.MARKET,
                timestamp=self.data_handler.get_current_date()
            )

            # 2. 更新组合价值
            self.portfolio.update_portfolio_value()

            # 3. 计算信号
            signals = self.strategy.calculate_signals(market_event)

            # 4. 处理信号
            for signal in signals:
                order = self.portfolio.update_signal(signal)
                if order:
                    fill = self.execution_handler.execute_order(order)
                    self.portfolio.update_fill(fill)

            # 5. 推进到下一个 bar
            if not self.data_handler.update_bars():
                break

        # 最终更新
        self.portfolio.update_portfolio_value()

        # 打印结果
        equity_df = pd.DataFrame(self.portfolio.equity_curve)
        equity_df.set_index('date', inplace=True)

        final_value = equity_df['total_value'].iloc[-1]
        total_return = (final_value / self.portfolio.initial_capital) - 1

        print(f"\n{'='*50}")
        print("回测完成")
        print(f"{'='*50}")
        print(f"最终资金: {final_value:,.2f}")
        print(f"总收益率: {total_return:.2%}")

        return equity_df


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    # 创建数据处理器
    data_handler = HistoricalDataHandler({'AAPL': df})

    # 创建策略
    strategy = SMACrossStrategyCustom(data_handler, fast_period=20, slow_period=50)

    # 创建投资组合
    portfolio = Portfolio(data_handler, initial_capital=100000)

    # 创建执行引擎
    execution = ExecutionHandler(commission_rate=0.001, slippage_rate=0.0005)

    # 创建回测引擎
    engine = BacktestEngine(data_handler, strategy, portfolio, execution)

    # 运行回测
    equity_curve = engine.run()

    # 绘制资金曲线
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(equity_curve.index, equity_curve['total_value'], label='策略')
    ax.axhline(y=100000, color='red', linestyle='--', label='初始资金')
    ax.set_title('资金曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('backtest_equity_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.6.4 练习题

**练习 1**：列举至少 5 种回测中常见的前视偏差，并为每种给出一个具体例子。

**练习 2**：使用 Backtrader 实现一个布林带均值回归策略的回测，包含完整的绩效分析。

**练习 3**：在自建回测框架中添加止损功能：当持仓亏损超过 5% 时自动平仓。

**练习 4**：讨论为什么回测的夏普比率通常高于实盘。除了前视偏差和过拟合，还有哪些因素导致这种差异？

**练习 5**：实现一个 Walk-Forward 优化回测，比较样本内和样本外的策略表现差异。

### 6.6.5 练习题参考答案

**练习 1 参考答案**：

5种常见前视偏差：

1. **当日收盘价信号**：使用当天收盘价生成信号并在当天执行。实际上收盘价在收盘时才知道，无法在盘中按收盘价交易。
2. **财务数据延迟**：使用财报发布当天的数据，但财报通常在收盘后发布。
3. **全样本统计量**：使用全样本的均值和标准差来标准化因子值。
4. **复权价格**：使用前复权价格（包含未来除权信息）而非后复权价格。
5. **成交量过滤**：使用当天完整成交量来决定是否交易，但实际中只能看到到当前时刻的成交量。

**练习 2 参考答案**：

```python
class BollingerBandsBT(bt.Strategy):
    """布林带均值回归策略 - Backtrader 版"""

    params = (('period', 20), ('devfactor', 2.0))

    def __init__(self):
        self.boll = bt.indicators.BollingerBands(
            self.data.close, period=self.params.period,
            devfactor=self.params.devfactor)
        self.order = None

    def next(self):
        if self.order:
            return

        if not self.position:
            if self.data.close[0] <= self.boll.lines.bot[0]:
                self.order = self.buy()
        else:
            if self.data.close[0] >= self.boll.lines.mid[0]:
                self.order = self.close()

    def notify_order(self, order):
        if order.status == order.Completed:
            self.order = None
```

**练习 3 参考答案**：

在 Portfolio 类中添加止损逻辑：

```python
def check_stop_loss(self, stop_loss_pct=0.05):
    """检查止损"""
    stop_orders = []
    for symbol in self.data_handler.symbols:
        if self.current_positions[symbol] > 0:
            price = self.data_handler.get_current_price(symbol)
            avg_cost = self.current_holdings[symbol] / self.current_positions[symbol]
            pnl_pct = (price - avg_cost) / avg_cost

            if pnl_pct < -stop_loss_pct:
                stop_orders.append(OrderEvent(
                    event_type=EventType.ORDER,
                    timestamp=self.data_handler.get_current_date(),
                    symbol=symbol,
                    direction=-1,
                    quantity=self.current_positions[symbol],
                    price=price
                ))
    return stop_orders
```

**练习 4 参考答案**：

回测夏普比率高于实盘的其他原因：

1. **流动性约束**：回测假设可以按任意价格交易，但实盘中大单会影响价格
2. **交易延迟**：回测假设瞬时执行，实盘中从信号到执行有延迟
3. **市场冲击**：回测通常不考虑大单对市场价格的冲击
4. **涨跌停限制**：回测中忽略涨跌停导致的无法交易
5. **分时数据精度**：日线回测无法捕捉日内波动
6. **策略衰减**：市场环境变化导致策略有效性随时间下降
7. **心理因素**：实盘中交易者可能无法严格执行策略（尤其在亏损时）

**练习 5 参考答案**：

```python
def walk_forward_backtest(data, train_months=24, test_months=12):
    """Walk-Forward 回测"""
    results = []
    start = 0

    while start + train_months + test_months <= len(data):
        # 训练集
        train = data.iloc[start:start + train_months]
        # 测试集
        test = data.iloc[start + train_months:start + train_months + test_months]

        # 在训练集上优化参数
        best_sharpe, best_params = optimize_on_train(train)

        # 在测试集上回测
        test_sharpe = backtest_with_params(test, best_params)

        results.append({
            'train_period': f"{train.index[0].date()} ~ {train.index[-1].date()}",
            'test_period': f"{test.index[0].date()} ~ {test.index[-1].date()}",
            'train_sharpe': best_sharpe,
            'test_sharpe': test_sharpe,
            'params': best_params
        })

        start += test_months

    return pd.DataFrame(results)
```

---

## 6.7 绩效评估

绩效评估是量化交易中不可或缺的环节。一个全面的绩效评估体系应该从收益、风险、风险调整收益等多个维度评估策略表现。

### 6.7.1 收益指标

#### 总收益率、年化收益率

**总收益率（Total Return）**：

$$
R_{\text{total}} = \frac{V_T - V_0}{V_0} = \prod_{t=1}^{T} (1 + r_t) - 1
$$

**年化收益率（Annualized Return）**：

$$
R_{\text{annual}} = (1 + R_{\text{total}})^{\frac{252}{T}} - 1
$$

其中 $T$ 为交易天数。

#### 超额收益率（Alpha）

**Jensen's Alpha**：

$$
\alpha = R_p - [R_f + \beta_p (R_M - R_f)]
$$

其中 $R_p$ 为组合收益，$R_f$ 为无风险利率，$R_M$ 为市场收益，$\beta_p$ 为组合 Beta。

Alpha 衡量了策略在控制市场风险后获得的超额收益。

### 6.7.2 风险指标

#### 波动率（年化）

**日波动率**：

$$
\sigma_{\text{daily}} = \sqrt{\frac{1}{T-1} \sum_{t=1}^{T} (r_t - \bar{r})^2}
$$

**年化波动率**：

$$
\sigma_{\text{annual}} = \sigma_{\text{daily}} \times \sqrt{252}
$$

#### 最大回撤（Max Drawdown）

**回撤（Drawdown）**：

$$
\text{DD}_t = \frac{V_t - V_{\max}(t)}{V_{\max}(t)}
$$

其中 $V_{\max}(t) = \max_{s \leq t} V_s$ 是到时刻 $t$ 为止的历史最高净值。

**最大回撤**：

$$
\text{MDD} = \min_{t} \text{DD}_t = \max_{t} \frac{V_{\max}(t) - V_t}{V_{\max}(t)}
$$

**最大回撤持续期**：

$$
\text{Duration}_{\max} = \arg\max_{t_1, t_2} (t_2 - t_1) \quad \text{s.t.} \quad V_{t_2} = V_{\max}(t_1)
$$

#### 下行风险（Downside Deviation）

**下行偏差**只考虑低于目标收益率的波动：

$$
\sigma_{\text{down}} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} \min(r_t - r_{\text{target}}, 0)^2}
$$

通常 $r_{\text{target}}$ 取无风险利率或 0。

### 6.7.3 风险调整收益

#### Sharpe Ratio（推导与计算）

**Sharpe Ratio** 由 William Sharpe 于1966年提出，是最广泛使用的风险调整收益指标。

**定义**：

$$
\text{Sharpe} = \frac{E[R_p] - R_f}{\sigma_p}
$$

**推导**：

考虑投资者在风险资产 $p$ 和无风险资产 $f$ 之间分配资金。设投资于风险资产的比例为 $w$，则：

$$
R_c = w R_p + (1-w) R_f
$$

$$
\sigma_c = w \sigma_p
$$

组合的 Sharpe Ratio：

$$
\text{SR}_c = \frac{R_c - R_f}{\sigma_c} = \frac{w(R_p - R_f)}{w \sigma_p} = \frac{R_p - R_f}{\sigma_p} = \text{SR}_p
$$

这说明：**在无风险利率可以自由借贷的假设下，任何组合的 Sharpe Ratio 都等于其风险资产的 Sharpe Ratio**。因此，Sharpe Ratio 衡量的是"每单位风险获得的超额收益"，不受杠杆影响。

**年化 Sharpe Ratio**：

$$
\text{Sharpe}_{\text{annual}} = \frac{R_{\text{annual}} - R_f}{\sigma_{\text{annual}}} = \frac{(R_{\text{daily}} - R_f/252) \times 252}{\sigma_{\text{daily}} \times \sqrt{252}}
$$

$$
= \frac{R_{\text{daily}} - R_f/252}{\sigma_{\text{daily}}} \times \sqrt{252}
$$

#### Sortino Ratio

$$
\text{Sortino} = \frac{E[R_p] - R_f}{\sigma_{\text{down}}}
$$

Sortino Ratio 只惩罚下行波动，更符合投资者对风险的真实感受。

#### Calmar Ratio

$$
\text{Calmar} = \frac{R_{\text{annual}}}{|\text{MDD}|}
$$

Calmar Ratio 衡量年化收益与最大回撤的关系。

#### Information Ratio

$$
\text{IR} = \frac{R_p - R_b}{\sigma_{p-b}} = \frac{\alpha}{\text{TE}}
$$

其中 $R_b$ 为基准收益，$\sigma_{p-b}$ 为跟踪误差（Tracking Error），$\alpha$ 为超额收益。

#### Treynor Ratio

$$
\text{Treynor} = \frac{R_p - R_f}{\beta_p}
$$

Treynor Ratio 使用 Beta（系统性风险）而非总风险（波动率）作为风险度量。

### 6.7.4 其他指标

#### 胜率、盈亏比

**胜率（Win Rate）**：

$$
\text{Win Rate} = \frac{N_{\text{win}}}{N_{\text{total}}}
$$

**盈亏比（Profit/Loss Ratio）**：

$$
\text{P/L Ratio} = \frac{\bar{G}}{|\bar{L}|}
$$

其中 $\bar{G}$ 为平均盈利交易的利润，$\bar{L}$ 为平均亏损交易的亏损。

**期望收益**：

$$
E[\text{Trade}] = \text{Win Rate} \times \bar{G} - (1 - \text{Win Rate}) \times |\bar{L}|
$$

或用盈亏比表示：

$$
E[\text{Trade}] = \text{Win Rate} \times \text{P/L Ratio} - (1 - \text{Win Rate})
$$

#### 换手率

$$
\text{Turnover} = \frac{\sum_{t=1}^{T} |\Delta w_t|}{2}
$$

其中 $\Delta w_t$ 为时刻 $t$ 的权重变化。

#### 月度/年度收益分布

分析收益的分布特征：偏度、峰度、正态性检验等。

### 6.7.5 Python 完整实现绩效分析工具

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class PerformanceAnalyzer:
    """绩效分析工具"""

    def __init__(self, returns, benchmark_returns=None, risk_free=0.03):
        """
        参数:
            returns: pd.Series, 策略日收益率
            benchmark_returns: pd.Series, 基准日收益率（可选）
            risk_free: 年化无风险利率
        """
        self.returns = returns.dropna()
        self.benchmark = benchmark_returns.dropna() if benchmark_returns is not None else None
        self.risk_free_daily = risk_free / 252

    def total_return(self):
        """总收益率"""
        return (1 + self.returns).prod() - 1

    def annual_return(self):
        """年化收益率"""
        total = self.total_return()
        n_years = len(self.returns) / 252
        return (1 + total) ** (1 / n_years) - 1

    def annual_volatility(self):
        """年化波动率"""
        return self.returns.std() * np.sqrt(252)

    def sharpe_ratio(self):
        """夏普比率"""
        excess = self.returns - self.risk_free_daily
        return excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0

    def sortino_ratio(self):
        """Sortino 比率"""
        excess = self.returns - self.risk_free_daily
        downside = excess[excess < 0]
        downside_std = downside.std() * np.sqrt(252) if len(downside) > 0 else 1
        return excess.mean() * 252 / downside_std

    def max_drawdown(self):
        """最大回撤"""
        cum_returns = (1 + self.returns).cumprod()
        cummax = cum_returns.cummax()
        drawdown = (cum_returns - cummax) / cummax
        return drawdown.min()

    def max_drawdown_duration(self):
        """最大回撤持续期（天）"""
        cum_returns = (1 + self.returns).cumprod()
        cummax = cum_returns.cummax()

        in_drawdown = cum_returns < cummax
        durations = []
        current_duration = 0

        for flag in in_drawdown:
            if flag:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                current_duration = 0

        return max(durations) if durations else 0

    def calmar_ratio(self):
        """Calmar 比率"""
        mdd = abs(self.max_drawdown())
        return self.annual_return() / mdd if mdd > 0 else 0

    def information_ratio(self):
        """信息比率"""
        if self.benchmark is None:
            return 0
        active = self.returns - self.benchmark
        return active.mean() / active.std() * np.sqrt(252) if active.std() > 0 else 0

    def treynor_ratio(self):
        """Treynor 比率"""
        if self.benchmark is None:
            return 0
        beta = self._calculate_beta()
        if beta == 0:
            return 0
        return (self.annual_return() - self.risk_free_daily * 252) / beta

    def win_rate(self):
        """胜率"""
        return (self.returns > 0).mean()

    def profit_loss_ratio(self):
        """盈亏比"""
        wins = self.returns[self.returns > 0]
        losses = self.returns[self.returns < 0]
        if len(losses) == 0:
            return np.inf
        return wins.mean() / abs(losses.mean())

    def skewness(self):
        """偏度"""
        return self.returns.skew()

    def kurtosis(self):
        """峰度（超额峰度）"""
        return self.returns.kurtosis()

    def var_historical(self, confidence=0.95):
        """历史模拟法 VaR"""
        return np.percentile(self.returns, (1 - confidence) * 100)

    def var_parametric(self, confidence=0.95):
        """参数法 VaR"""
        z = norm.ppf(1 - confidence)
        return self.returns.mean() + z * self.returns.std()

    def cvar(self, confidence=0.95):
        """条件 VaR (CVaR/ES)"""
        var = self.var_historical(confidence)
        return self.returns[self.returns <= var].mean()

    def monthly_returns(self):
        """月度收益"""
        return (1 + self.returns).resample('M').prod() - 1

    def yearly_returns(self):
        """年度收益"""
        return (1 + self.returns).resample('Y').prod() - 1

    def _calculate_beta(self):
        """计算 Beta"""
        if self.benchmark is None:
            return 0
        common = self.returns.index.intersection(self.benchmark.index)
        cov = np.cov(self.returns[common], self.benchmark[common])
        return cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0

    def generate_report(self):
        """生成完整绩效报告"""
        print(f"\n{'='*60}")
        print("绩效分析报告")
        print(f"{'='*60}")

        print(f"\n--- 收益指标 ---")
        print(f"总收益率:       {self.total_return():.2%}")
        print(f"年化收益率:     {self.annual_return():.2%}")

        if self.benchmark is not None:
            bench_total = (1 + self.benchmark).prod() - 1
            print(f"基准收益率:     {bench_total:.2%}")
            print(f"超额收益:       {self.total_return() - bench_total:.2%}")

        print(f"\n--- 风险指标 ---")
        print(f"年化波动率:     {self.annual_volatility():.2%}")
        print(f"最大回撤:       {self.max_drawdown():.2%}")
        print(f"最大回撤持续期: {self.max_drawdown_duration()} 天")
        print(f"下行偏差:       {self.returns[self.returns < 0].std() * np.sqrt(252):.2%}")

        print(f"\n--- 风险调整收益 ---")
        print(f"Sharpe Ratio:   {self.sharpe_ratio():.2f}")
        print(f"Sortino Ratio:  {self.sortino_ratio():.2f}")
        print(f"Calmar Ratio:   {self.calmar_ratio():.2f}")
        print(f"Information Ratio: {self.information_ratio():.2f}")
        print(f"Treynor Ratio:  {self.treynor_ratio():.2f}")

        print(f"\n--- 交易统计 ---")
        print(f"胜率:           {self.win_rate():.2%}")
        print(f"盈亏比:         {self.profit_loss_ratio():.2f}")

        print(f"\n--- 分布特征 ---")
        print(f"偏度:           {self.skewness():.4f}")
        print(f"峰度:           {self.kurtosis():.4f}")

        print(f"\n--- VaR (95%) ---")
        print(f"历史 VaR:       {self.var_historical(0.95):.2%}")
        print(f"参数 VaR:       {self.var_parametric(0.95):.2%}")
        print(f"CVaR/ES:        {self.cvar(0.95):.2%}")

        # 月度收益
        monthly = self.monthly_returns()
        print(f"\n--- 月度收益 ---")
        print(f"平均月收益:     {monthly.mean():.2%}")
        print(f"月收益标准差:   {monthly.std():.2%}")
        print(f"正收益月份占比: {(monthly > 0).mean():.2%}")

    def plot_performance(self):
        """绘制绩效图表"""
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))

        # 1. 累计收益曲线
        ax1 = axes[0, 0]
        cum_returns = (1 + self.returns).cumprod()
        ax1.plot(cum_returns.index, cum_returns, label='策略', color='blue')
        if self.benchmark is not None:
            cum_bench = (1 + self.benchmark).cumprod()
            ax1.plot(cum_bench.index, cum_bench, label='基准', color='gray')
        ax1.set_title('累计收益')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 回撤
        ax2 = axes[0, 1]
        cummax = cum_returns.cummax()
        drawdown = (cum_returns - cummax) / cummax * 100
        ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax2.set_title('回撤 (%)')
        ax2.grid(True, alpha=0.3)

        # 3. 日收益分布
        ax3 = axes[1, 0]
        ax3.hist(self.returns, bins=50, density=True, alpha=0.7, color='blue')
        x = np.linspace(self.returns.min(), self.returns.max(), 100)
        ax3.plot(x, norm.pdf(x, self.returns.mean(), self.returns.std()),
                 'r-', linewidth=2, label='正态分布')
        ax3.set_title('日收益率分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 月度收益热力图
        ax4 = axes[1, 1]
        monthly = self.monthly_returns() * 100
        monthly_table = monthly.unstack()
        # 简化：绘制月度收益柱状图
        colors = ['green' if v > 0 else 'red' for v in monthly]
        ax4.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.7)
        ax4.axhline(y=0, color='black', linewidth=0.5)
        ax4.set_title('月度收益 (%)')
        ax4.grid(True, alpha=0.3)

        # 5. 滚动夏普比率
        ax5 = axes[2, 0]
        rolling_sharpe = (self.returns.rolling(252).mean() - self.risk_free_daily) / \
                         self.returns.rolling(252).std() * np.sqrt(252)
        ax5.plot(rolling_sharpe.index, rolling_sharpe, color='purple')
        ax5.axhline(y=0, color='black', linewidth=0.5)
        ax5.set_title('滚动年化夏普比率（252日）')
        ax5.grid(True, alpha=0.3)

        # 6. 收益 vs 风险散点图（年度）
        ax6 = axes[2, 1]
        yearly = self.yearly_returns() * 100
        yearly_vol = self.returns.resample('Y').std() * np.sqrt(252) * 100
        ax6.scatter(yearly_vol, yearly, s=50, color='blue')
        for i, year in enumerate(yearly.index):
            ax6.annotate(str(year.year), (yearly_vol.iloc[i], yearly.iloc[i]))
        ax6.set_xlabel('年化波动率 (%)')
        ax6.set_ylabel('年化收益率 (%)')
        ax6.set_title('年度收益-风险')
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    import yfinance as yf

    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')

    market = yf.Ticker('SPY')
    df_market = market.history(start='2020-01-01', end='2024-12-31')

    # 计算收益率
    stock_returns = df['Close'].pct_change().dropna()
    market_returns = df_market['Close'].pct_change().dropna()

    # 对齐
    common = stock_returns.index.intersection(market_returns.index)
    stock_returns = stock_returns.loc[common]
    market_returns = market_returns.loc[common]

    # 绩效分析
    analyzer = PerformanceAnalyzer(stock_returns, market_returns)
    analyzer.generate_report()

    fig = analyzer.plot_performance()
    plt.savefig('performance_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.7.6 练习题

**练习 1**：推导 Sharpe Ratio 为什么不受杠杆影响。如果借贷利率不等于无风险利率（即存在借贷利差），Sharpe Ratio 还是不受杠杆影响吗？

**练习 2**：计算以下两个策略的 Sharpe Ratio、Sortino Ratio 和 Calmar Ratio，并比较它们的优劣：
- 策略 A：年化收益 15%，年化波动率 20%，最大回撤 25%
- 策略 B：年化收益 10%，年化波动率 8%，最大回撤 5%

**练习 3**：编写 Python 代码，对一只股票过去 5 年的日收益率进行正态性检验（Jarque-Bera 检验），并分析收益率分布的偏度和峰度。

**练习 4**：实现一个滚动绩效分析工具，计算策略在过去 1 年、3 年、5 年的滚动年化收益、夏普比率和最大回撤。

**练习 5**：解释为什么 Sortino Ratio 通常高于 Sharpe Ratio。在什么情况下两者会非常接近？

### 6.7.7 练习题参考答案

**练习 1 参考答案**：

设杠杆倍数为 $L$，借贷利率为 $r_b$（可能不等于 $r_f$）。

$$
R_L = L \cdot R_p - (L-1) \cdot r_b
$$

$$
\sigma_L = L \cdot \sigma_p
$$

$$
\text{Sharpe}_L = \frac{R_L - r_f}{\sigma_L} = \frac{L(R_p - r_b) + (r_b - r_f)}{L \sigma_p}
$$

当 $r_b = r_f$ 时：

$$
\text{Sharpe}_L = \frac{L(R_p - r_f)}{L \sigma_p} = \frac{R_p - r_f}{\sigma_p} = \text{Sharpe}_p
$$

当 $r_b \neq r_f$ 时（如 $r_b > r_f$，通常杠杆借贷利率高于无风险利率）：

$$
\text{Sharpe}_L = \frac{R_p - r_b}{\sigma_p} + \frac{r_b - r_f}{L \sigma_p}
$$

此时 Sharpe Ratio 受杠杆影响。当 $L$ 增大时，第二项趋近于 0，Sharpe Ratio 趋近于 $\frac{R_p - r_b}{\sigma_p}$，这低于原始 Sharpe Ratio（因为 $r_b > r_f$）。

**练习 2 参考答案**：

策略 A：
- Sharpe = (15% - 3%) / 20% = 0.60
- Sortino（假设下行偏差为 15%）：(15% - 3%) / 15% = 0.80
- Calmar = 15% / 25% = 0.60

策略 B：
- Sharpe = (10% - 3%) / 8% = 0.875
- Sortino（假设下行偏差为 5%）：(10% - 3%) / 5% = 1.40
- Calmar = 10% / 5% = 2.00

结论：策略 B 在所有风险调整指标上都优于策略 A，尽管绝对收益较低。策略 B 的风险控制更好，回撤更小。

**练习 3 参考答案**：

```python
from scipy.stats import jarque_bera

# 假设 returns 是股票日收益率序列
jb_stat, jb_pvalue = jarque_bera(returns)

print(f"Jarque-Bera 统计量: {jb_stat:.4f}")
print(f"p 值: {jb_pvalue:.4f}")
print(f"结论: {'拒绝正态假设' if jb_pvalue < 0.05 else '不能拒绝正态假设'}")
print(f"偏度: {returns.skew():.4f}")
print(f"峰度: {returns.kurtosis():.4f}")
```

**练习 4 参考答案**：

```python
def rolling_performance(returns, windows=[252, 756, 1260]):
    """滚动绩效分析"""
    results = {}
    for w in windows:
        ann_ret = returns.rolling(w).apply(lambda x: (1+x).prod()**(252/len(x))-1)
        ann_vol = returns.rolling(w).std() * np.sqrt(252)
        sharpe = (ann_ret - 0.03) / ann_vol

        cum = (1 + returns).cumprod()
        cummax = cum.cummax()
        dd = (cum - cummax) / cummax
        rolling_dd = dd.rolling(w).min()

        results[f'{w//252}Y'] = {
            'annual_return': ann_ret,
            'sharpe': sharpe,
            'max_drawdown': rolling_dd
        }
    return results
```

**练习 5 参考答案**：

Sortino Ratio 通常高于 Sharpe Ratio，因为：

$$
\sigma_{\text{down}} \leq \sigma_{\text{total}}
$$

下行偏差只计算负收益的波动，小于或等于总波动率。分母更小，比率更大。

当收益率分布完全对称且没有负收益时，$\sigma_{\text{down}} = \sigma_{\text{total}}$，两者相等。但实际上这种情况极为罕见。

当收益分布左偏（负偏）时，下行偏差占总波动的比例更大，Sortino 与 Sharpe 的差距会缩小。

---

## 6.8 风险管理

风险管理是量化交易中**最重要但最容易被忽视**的环节。一个没有良好风险管理的策略，即使回测表现再好，也可能在实盘中遭遇灾难性损失。

### 6.8.1 VaR（风险价值）

**VaR（Value at Risk，风险价值）** 是衡量投资组合在给定置信水平和时间区间内可能遭受的最大损失的指标。

**数学定义**：

$$
P(\text{Loss} > \text{VaR}_{\alpha}) = 1 - \alpha
$$

即在置信水平 $\alpha$ 下，损失超过 VaR 的概率为 $1-\alpha$。

例如，95% VaR 为 100 万意味着：有 95% 的概率，一天的损失不会超过 100 万。

#### 历史模拟法

**原理**：直接使用历史收益率的分位数作为 VaR 的估计。

$$
\text{VaR}_{\alpha}^{\text{hist}} = -\text{Percentile}(R, (1-\alpha) \times 100)
$$

**优点**：
- 不需要假设收益分布
- 计算简单
- 自然包含肥尾效应

**缺点**：
- 依赖历史数据的质量和长度
- 假设历史会重演
- 对最近的市场变化不敏感

#### 参数法（方差-协方差法）

**假设**：收益率服从正态分布 $R \sim N(\mu, \sigma^2)$。

$$
\text{VaR}_{\alpha}^{\text{param}} = \mu + z_{1-\alpha} \cdot \sigma
$$

其中 $z_{1-\alpha}$ 是标准正态分布的 $(1-\alpha)$ 分位数。

**公式推导**：

设 $R \sim N(\mu, \sigma^2)$，则：

$$
P(R < \mu + z_{1-\alpha} \cdot \sigma) = 1 - \alpha
$$

因此，在置信水平 $\alpha$ 下，最小收益（即最大损失的负数）为：

$$
R_{\min} = \mu + z_{1-\alpha} \cdot \sigma
$$

VaR（以损失的正数表示）：

$$
\text{VaR}_{\alpha} = -R_{\min} = -(\mu + z_{1-\alpha} \cdot \sigma)
$$

对于 95% 置信水平，$z_{0.05} = -1.645$：

$$
\text{VaR}_{0.95} = -(\mu - 1.645\sigma) = 1.645\sigma - \mu
$$

**投资组合 VaR**：

对于包含 $n$ 个资产的投资组合：

$$
\text{VaR}_p = z_{1-\alpha} \cdot \sqrt{\mathbf{w}' \boldsymbol{\Sigma} \mathbf{w}}
$$

其中 $\mathbf{w}$ 为权重向量，$\boldsymbol{\Sigma}$ 为协方差矩阵。

#### 蒙特卡洛法

**原理**：通过模拟大量随机场景来估计 VaR。

**步骤**：
1. 确定收益率的分布模型（如正态、t 分布、GARCH）
2. 估计模型参数
3. 生成大量（如 10000 次）随机收益率
4. 计算每个场景下的投资组合价值
5. 取损失分布的 $(1-\alpha)$ 分位数

**数学表达**：

$$
\text{VaR}_{\alpha}^{\text{MC}} = -\text{Percentile}(\{V_1, V_2, \ldots, V_N\}, (1-\alpha) \times 100)
$$

其中 $V_i = V_0 \times (1 + R_i^{sim})$，$R_i^{sim}$ 为第 $i$ 次模拟的收益率。

#### CVaR/ES（条件风险价值）

**CVaR（Conditional VaR）**，又称 **ES（Expected Shortfall，期望短缺）**，衡量的是在损失超过 VaR 时的**平均损失**。

$$
\text{CVaR}_{\alpha} = E[\text{Loss} | \text{Loss} > \text{VaR}_{\alpha}]
$$

**数学表达**：

$$
\text{CVaR}_{\alpha} = -\frac{1}{1-\alpha} \int_{-\infty}^{q_\alpha} x \cdot f(x) dx
$$

其中 $q_\alpha$ 是收益率的 $(1-\alpha)$ 分位数，$f(x)$ 是概率密度函数。

**CVaR 的优势**：
- 满足**一致性风险度量（Coherent Risk Measure）**的四个公理
- VaR 不满足次可加性（两个组合的 VaR 之和可能大于合并后的 VaR），但 CVaR 满足
- CVaR 考虑了尾部风险的严重程度

#### Python 完整实现三种 VaR 方法

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, t
from scipy.optimize import minimize

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class VaRCalculator:
    """VaR 计算工具"""

    def __init__(self, returns, portfolio_value=1000000):
        """
        参数:
            returns: pd.Series 或 pd.DataFrame, 日收益率
            portfolio_value: 投资组合价值
        """
        self.returns = returns
        self.portfolio_value = portfolio_value

    def var_historical(self, confidence=0.95):
        """历史模拟法 VaR"""
        if isinstance(self.returns, pd.DataFrame):
            # 投资组合收益率
            port_returns = self.returns.mean(axis=1)
        else:
            port_returns = self.returns

        var_pct = np.percentile(port_returns, (1 - confidence) * 100)
        var_amount = self.portfolio_value * var_pct

        return {
            'method': '历史模拟法',
            'confidence': confidence,
            'VaR (%)': var_pct,
            'VaR (金额)': var_amount
        }

    def var_parametric(self, confidence=0.95):
        """参数法（方差-协方差法）VaR"""
        if isinstance(self.returns, pd.DataFrame):
            port_returns = self.returns.mean(axis=1)
        else:
            port_returns = self.returns

        mu = port_returns.mean()
        sigma = port_returns.std()
        z = norm.ppf(1 - confidence)

        var_pct = mu + z * sigma
        var_amount = self.portfolio_value * var_pct

        return {
            'method': '参数法',
            'confidence': confidence,
            'mu': mu,
            'sigma': sigma,
            'z_score': z,
            'VaR (%)': var_pct,
            'VaR (金额)': var_amount
        }

    def var_monte_carlo(self, confidence=0.95, n_simulations=10000):
        """蒙特卡洛法 VaR"""
        if isinstance(self.returns, pd.DataFrame):
            port_returns = self.returns.mean(axis=1)
        else:
            port_returns = self.returns

        mu = port_returns.mean()
        sigma = port_returns.std()

        # 模拟收益率
        simulated_returns = np.random.normal(mu, sigma, n_simulations)

        # 计算模拟损失
        simulated_values = self.portfolio_value * (1 + simulated_returns)
        losses = self.portfolio_value - simulated_values

        var_amount = np.percentile(losses, confidence * 100)
        var_pct = var_amount / self.portfolio_value

        return {
            'method': '蒙特卡洛法',
            'confidence': confidence,
            'n_simulations': n_simulations,
            'VaR (%)': var_pct,
            'VaR (金额)': var_amount
        }

    def cvar(self, confidence=0.95):
        """条件 VaR (CVaR/ES)"""
        if isinstance(self.returns, pd.DataFrame):
            port_returns = self.returns.mean(axis=1)
        else:
            port_returns = self.returns

        var_pct = np.percentile(port_returns, (1 - confidence) * 100)
        tail_returns = port_returns[port_returns <= var_pct]
        cvar_pct = tail_returns.mean()
        cvar_amount = self.portfolio_value * cvar_pct

        return {
            'method': 'CVaR/ES',
            'confidence': confidence,
            'CVaR (%)': cvar_pct,
            'CVaR (金额)': cvar_amount
        }

    def compare_methods(self, confidence=0.95):
        """比较三种 VaR 方法"""
        hist = self.var_historical(confidence)
        param = self.var_parametric(confidence)
        mc = self.var_monte_carlo(confidence)
        cvar = self.cvar(confidence)

        print(f"\n{'='*60}")
        print(f"VaR 比较（置信水平 {confidence:.0%}，组合价值 {self.portfolio_value:,.0f}）")
        print(f"{'='*60}")
        print(f"{'方法':<15} {'VaR (%)':<12} {'VaR (金额)':<15}")
        print(f"{'-'*42}")
        print(f"{hist['method']:<15} {hist['VaR (%)']:<12.4f} {hist['VaR (金额)']:<15,.2f}")
        print(f"{param['method']:<15} {param['VaR (%)']:<12.4f} {param['VaR (金额)']:<15,.2f}")
        print(f"{mc['method']:<15} {mc['VaR (%)']:<12.4f} {mc['VaR (金额)']:<15,.2f}")
        print(f"{cvar['method']:<15} {cvar['CVaR (%)']:<12.4f} {cvar['CVaR (金额)']:<15,.2f}")

        return {
            'historical': hist,
            'parametric': param,
            'monte_carlo': mc,
            'cvar': cvar
        }

    def plot_var(self, confidence=0.95):
        """绘制 VaR 图"""
        if isinstance(self.returns, pd.DataFrame):
            port_returns = self.returns.mean(axis=1)
        else:
            port_returns = self.returns

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：收益率分布与 VaR
        ax1 = axes[0]
        ax1.hist(port_returns, bins=50, density=True, alpha=0.7, color='blue')

        var_hist = self.var_historical(confidence)
        var_param = self.var_parametric(confidence)

        ax1.axvline(x=var_hist['VaR (%)'], color='red', linewidth=2,
                    linestyle='--', label=f'VaR (历史) = {var_hist["VaR (%)"]:.4f}')
        ax1.axvline(x=var_param['VaR (%)'], color='orange', linewidth=2,
                    linestyle='--', label=f'VaR (参数) = {var_param["VaR (%)"]:.4f}')

        # 标记尾部区域
        ax1.fill_between(port_returns.values, 0, ax1.get_ylim()[1],
                          where=port_returns.values <= var_hist['VaR (%)'],
                          alpha=0.3, color='red', label=f'尾部 {(1-confidence)*100:.0f}%')

        ax1.set_title(f'收益率分布与 VaR ({confidence:.0%})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 右图：损失分布
        ax2 = axes[1]
        losses = -port_returns * self.portfolio_value
        ax2.hist(losses, bins=50, density=True, alpha=0.7, color='red')

        cvar = self.cvar(confidence)
        ax2.axvline(x=-var_hist['VaR (金额)'], color='darkred', linewidth=2,
                    linestyle='--', label=f'VaR = {-var_hist["VaR (金额)"]:,.0f}')
        ax2.axvline(x=-cvar['CVaR (金额)'], color='black', linewidth=2,
                    label=f'CVaR = {-cvar["CVaR (金额)"]:,.0f}')

        ax2.set_title('损失分布与 VaR/CVaR')
        ax2.set_xlabel('损失金额')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    import yfinance as yf

    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2020-01-01', end='2024-12-31')
    returns = df['Close'].pct_change().dropna()

    # 计算 VaR
    var_calc = VaRCalculator(returns, portfolio_value=1000000)
    results = var_calc.compare_methods(confidence=0.95)

    # 绘图
    fig = var_calc.plot_var(confidence=0.95)
    plt.savefig('var_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
```

### 6.8.2 压力测试

#### 历史情景分析

使用历史上极端事件的数据来评估当前组合的潜在损失。

**常见历史情景**：
- 2008年金融危机（2008-09-15 雷曼破产）
- 2020年新冠疫情暴跌（2020-03-23）
- 1987年黑色星期一
- 2010年闪崩（Flash Crash）
- 2022年俄乌冲突

**计算方法**：

$$
\text{Stress Loss} = \sum_{i=1}^{n} w_i \times P_i \times R_i^{\text{stress}}
$$

其中 $R_i^{\text{stress}}$ 是资产 $i$ 在压力情景下的收益率。

#### 假设情景分析

构造假设的极端情景，评估组合承受能力。

**常见假设情景**：
- 利率上升 200bp
- VIX 飙升到 50
- 股市下跌 30%
- 信用利差扩大 300bp
- 汇率波动 10%

#### Python 实现

```python
class StressTest:
    """压力测试工具"""

    def __init__(self, portfolio_weights, asset_returns):
        """
        参数:
            portfolio_weights: dict, {symbol: weight}
            asset_returns: DataFrame, 历史收益率
        """
        self.weights = portfolio_weights
        self.returns = asset_returns

    def historical_scenario(self, scenario_name, date):
        """
        历史情景分析

        参数:
            scenario_name: 情景名称
            date: 历史日期
        """
        print(f"\n历史情景: {scenario_name} ({date})")

        for symbol, weight in self.weights.items():
            if symbol in self.returns.columns:
                stress_return = self.returns.loc[date, symbol]
                loss = weight * stress_return * 1000000  # 假设组合100万
                print(f"  {symbol}: 收益率={stress_return:.2%}, 损失={loss:,.0f}")

    def hypothetical_scenario(self, scenario_shocks):
        """
        假设情景分析

        参数:
            scenario_shocks: dict, {symbol: shock_return}
        """
        total_loss = 0
        print(f"\n假设情景分析:")
        for symbol, shock in scenario_shocks.items():
            weight = self.weights.get(symbol, 0)
            loss = weight * shock * 1000000
            total_loss += loss
            print(f"  {symbol}: 权重={weight:.2%}, 冲击={shock:.2%}, 损失={loss:,.0f}")

        print(f"  总损失: {total_loss:,.0f}")
        return total_loss

    def worst_case_scenarios(self, n_scenarios=5):
        """找出历史上最差的 N 天"""
        port_returns = sum(
            self.weights.get(col, 0) * self.returns[col]
            for col in self.returns.columns
        )

        worst_days = port_returns.nsmallest(n_scenarios)

        print(f"\n历史上最差 {n_scenarios} 天:")
        for date, ret in worst_days.items():
            print(f"  {date.date()}: 组合收益率={ret:.2%}")

        return worst_days


# 运行示例
if __name__ == "__main__":
    # 假设组合
    weights = {'AAPL': 0.3, 'MSFT': 0.3, 'GOOGL': 0.2, 'SPY': 0.2}

    # 获取数据
    data = {}
    for symbol in weights:
        t = yf.Ticker(symbol)
        df = t.history(start='2020-01-01', end='2024-12-31')
        data[symbol] = df['Close'].pct_change()

    returns_df = pd.DataFrame(data).dropna()

    # 压力测试
    stress = StressTest(weights, returns_df)

    # 历史情景
    stress.historical_scenario("新冠疫情暴跌", "2020-03-16")

    # 假设情景
    stress.hypothetical_scenario({
        'AAPL': -0.20, 'MSFT': -0.15, 'GOOGL': -0.25, 'SPY': -0.30
    })

    # 最差情景
    stress.worst_case_scenarios(5)
```

### 6.8.3 仓位管理

#### 等权重

最简单的仓位管理方法：

$$
w_i = \frac{1}{N}, \quad \forall i
$$

#### 风险平价（Risk Parity）

**风险平价**的核心思想是：每个资产对组合总风险的贡献相等。

**风险贡献**：

$$
\text{RC}_i = w_i \cdot \frac{(\boldsymbol{\Sigma} \mathbf{w})_i}{\sqrt{\mathbf{w}' \boldsymbol{\Sigma} \mathbf{w}}}
$$

**风险平价条件**：

$$
\text{RC}_i = \text{RC}_j, \quad \forall i, j
$$

即：

$$
w_i \cdot (\boldsymbol{\Sigma} \mathbf{w})_i = w_j \cdot (\boldsymbol{\Sigma} \mathbf{w})_j, \quad \forall i, j
$$

**求解方法**：

最小化风险贡献的方差：

$$
\min_{\mathbf{w}} \sum_{i=1}^{n} \sum_{j=1}^{n} (\text{RC}_i - \text{RC}_j)^2
$$

#### Kelly 准则

**Kelly 准则** 由 John Kelly 于1956年提出，用于确定在已知胜率和赔率情况下的最优下注比例。

**Kelly 公式推导**：

考虑一个二元赌局：赢的概率为 $p$，赢的赔率为 $b$（即赢1元赌注获得 $b$ 元）；输的概率为 $q = 1-p$，输则失去赌注。

设下注比例为 $f$，则长期增长率（对数期望收益）为：

$$
G(f) = p \ln(1 + bf) + q \ln(1 - f)
$$

对 $f$ 求导并令其为零：

$$
\frac{dG}{df} = \frac{pb}{1+bf} - \frac{q}{1-f} = 0
$$

$$
pb(1-f) = q(1+bf)
$$

$$
pb - pbf = q + qbf
$$

$$
pb - q = f(pb + q) = f(pb + 1 - p)
$$

$$
\boxed{f^* = \frac{pb - q}{b} = \frac{pb - (1-p)}{b} = p - \frac{q}{b}}
$$

**简化形式**（当赔率 $b = 1$ 时）：

$$
f^* = p - q = 2p - 1
$$

**连续版本**（用于交易）：

对于收益率为正态分布的交易：

$$
f^* = \frac{\mu}{\sigma^2}
$$

其中 $\mu$ 为期望收益率，$\sigma^2$ 为收益率的方差。

**半 Kelly**：

实践中通常使用 Kelly 的一半（Half Kelly），因为：

1. Kelly 公式假设精确知道 $p$ 和 $b$，实际中这些参数是估计值
2. 全 Kelly 的波动极大，实际中难以承受
3. 半 Kelly 只损失约 25% 的长期增长率，但大幅降低波动

$$
f_{\text{half}} = \frac{f^*}{2}
$$

#### Python 实现

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class PositionSizer:
    """仓位管理工具"""

    @staticmethod
    def equal_weight(n_assets):
        """等权"""
        return np.ones(n_assets) / n_assets

    @staticmethod
    def risk_parity(cov_matrix):
        """
        风险平价

        参数:
            cov_matrix: 协方差矩阵 (N x N)
        返回:
            ndarray, 最优权重
        """
        n = cov_matrix.shape[0]

        def risk_parity_objective(w):
            """目标函数：最小化风险贡献差异"""
            port_var = w @ cov_matrix @ w
            marginal_contrib = cov_matrix @ w
            risk_contrib = w * marginal_contrib / np.sqrt(port_var)
            target_rc = np.sqrt(port_var) / n  # 目标：等风险贡献

            return np.sum((risk_contrib - target_rc) ** 2)

        # 约束：权重之和为1，权重非负
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n)]
        w0 = np.ones(n) / n  # 初始值：等权

        result = minimize(
            risk_parity_objective,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        if result.success:
            weights = result.x
            # 打印风险贡献
            port_var = weights @ cov_matrix @ weights
            marginal = cov_matrix @ weights
            rc = weights * marginal / np.sqrt(port_var)

            print("风险平价权重:")
            for i, (w, r) in enumerate(zip(weights, rc)):
                print(f"  资产 {i+1}: 权重={w:.4f}, 风险贡献={r:.4f}")

            return weights
        else:
            print("优化失败，使用等权")
            return np.ones(n) / n

    @staticmethod
    def kelly_criterion(win_rate, avg_win, avg_loss):
        """
        Kelly 准则

        参数:
            win_rate: 胜率
            avg_win: 平均盈利
            avg_loss: 平均亏损（正数）
        返回:
            float, 最优仓位比例
        """
        p = win_rate
        q = 1 - p
        b = avg_win / avg_loss  # 赔率

        kelly = (p * b - q) / b

        print(f"\nKelly 准则:")
        print(f"  胜率: {p:.2%}")
        print(f"  赔率: {b:.2f}")
        print(f"  Kelly 比例: {kelly:.2%}")
        print(f"  半 Kelly: {kelly/2:.2%}")

        return kelly

    @staticmethod
    def kelly_continuous(mean_return, volatility):
        """
        连续版 Kelly（正态分布假设）

        参数:
            mean_return: 期望日收益率
            volatility: 日波动率
        """
        kelly = mean_return / (volatility ** 2)
        print(f"\n连续版 Kelly:")
        print(f"  期望日收益: {mean_return:.6f}")
        print(f"  日波动率: {volatility:.6f}")
        print(f"  Kelly 比例: {kelly:.2%}")
        print(f"  半 Kelly: {kelly/2:.2%}")
        return kelly


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 风险平价
    cov = np.array([
        [0.04, 0.006, 0.002],
        [0.006, 0.09, 0.009],
        [0.002, 0.009, 0.01]
    ])

    sizer = PositionSizer()
    rp_weights = sizer.risk_parity(cov)

    # Kelly 准则
    sizer.kelly_criterion(win_rate=0.55, avg_win=1.5, avg_loss=1.0)

    # 连续版 Kelly
    sizer.kelly_continuous(mean_return=0.001, volatility=0.02)
```

### 6.8.4 止损策略

#### 固定比例止损

$$
\text{Stop Price} = \text{Entry Price} \times (1 - s\%)
$$

其中 $s\%$ 为止损比例（如 5%）。

#### ATR 止损

使用 ATR（Average True Range）动态设置止损距离：

$$
\text{Stop Price} = \text{Entry Price} - n \times \text{ATR}
$$

其中 $n$ 通常取 2-3。

**ATR 的优势**：在高波动时止损距离更大，低波动时止损距离更小，适应市场状态。

#### 追踪止损

止损价格随价格上涨而上移，但不随价格下跌而下移：

$$
\text{Trailing Stop}_t = \max(\text{Trailing Stop}_{t-1}, P_t \times (1 - t\%))
$$

其中 $t\%$ 为追踪止损比例。

#### Python 实现

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class StopLossManager:
    """止损管理工具"""

    @staticmethod
    def fixed_stop_loss(prices, stop_pct=0.05):
        """
        固定比例止损

        参数:
            prices: pd.Series, 持仓期间价格序列
            stop_pct: 止损比例
        返回:
            pd.Series, 止损价格序列
        """
        entry_price = prices.iloc[0]
        stop_price = entry_price * (1 - stop_pct)
        return pd.Series([stop_price] * len(prices), index=prices.index)

    @staticmethod
    def atr_stop_loss(prices, atr_period=14, atr_multiplier=2.0):
        """
        ATR 止损

        参数:
            prices: DataFrame, 需包含 High, Low, Close
            atr_period: ATR 周期
            atr_multiplier: ATR 倍数
        返回:
            pd.Series, 止损价格序列
        """
        high = prices['High']
        low = prices['Low']
        close = prices['Close']

        # 计算 True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # 计算 ATR
        atr = tr.rolling(window=atr_period).mean()

        # 止损价格
        stop_prices = close - atr_multiplier * atr

        return stop_prices

    @staticmethod
    def trailing_stop(prices, trailing_pct=0.10):
        """
        追踪止损

        参数:
            prices: pd.Series, 价格序列
            trailing_pct: 追踪止损比例
        返回:
            pd.Series, 追踪止损价格序列
        """
        stop_prices = pd.Series(index=prices.index, dtype=float)
        peak = prices.iloc[0]

        for i, (date, price) in enumerate(prices.items()):
            if price > peak:
                peak = price
            stop_prices.iloc[i] = peak * (1 - trailing_pct)

        return stop_prices

    @staticmethod
    def check_stop_hit(prices, stop_prices):
        """
        检查是否触发止损

        返回:
            int, 触发止损的日期索引（未触发返回 -1）
        """
        for i in range(len(prices)):
            if prices.iloc[i] <= stop_prices.iloc[i]:
                return i
        return -1

    @staticmethod
    def plot_stop_loss(prices, stop_prices, title="止损策略"):
        """绘制止损图"""
        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(prices.index, prices, label='价格', color='black', linewidth=0.8)
        ax.plot(stop_prices.index, stop_prices, label='止损线', color='red',
                linestyle='--', linewidth=0.8)

        # 标记止损触发点
        stop_idx = StopLossManager.check_stop_hit(prices, stop_prices)
        if stop_idx >= 0:
            ax.scatter(prices.index[stop_idx], prices.iloc[stop_idx],
                       color='red', s=100, zorder=5, label='止损触发')
            ax.axvline(x=prices.index[stop_idx], color='red', alpha=0.3)

        ax.fill_between(prices.index, prices, stop_prices,
                          where=prices <= stop_prices,
                          alpha=0.1, color='red')

        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ==================== 运行示例 ====================
if __name__ == "__main__":
    # 获取数据
    ticker = yf.Ticker('AAPL')
    df = ticker.history(start='2023-01-01', end='2024-12-31')

    # 固定止损
    fixed_stop = StopLossManager.fixed_stop_loss(df['Close'], stop_pct=0.05)
    fig1 = StopLossManager.plot_stop_loss(df['Close'], fixed_stop, "固定止损 (5%)")

    # ATR 止损
    atr_stop = StopLossManager.atr_stop_loss(df, atr_period=14, atr_multiplier=2.0)
    fig2 = StopLossManager.plot_stop_loss(df['Close'], atr_stop, "ATR 止损 (2x ATR)")

    # 追踪止损
    trailing_stop = StopLossManager.trailing_stop(df['Close'], trailing_pct=0.10)
    fig3 = StopLossManager.plot_stop_loss(df['Close'], trailing_stop, "追踪止损 (10%)")

    plt.show()
```

### 6.8.5 练习题

**练习 1**：解释为什么 CVaR 是比 VaR 更好的风险度量。使用一个具体的数值例子说明 VaR 不满足次可加性。

**练习 2**：使用 Python 对一个包含 5 只股票的投资组合计算 95% 和 99% VaR（三种方法），并比较结果差异。

**练习 3**：推导 Kelly 公式的连续版本。假设某策略的日收益率为 $N(0.001, 0.02^2)$，计算 Kelly 最优仓位比例。

**练习 4**：实现一个动态止损系统，结合 ATR 止损和追踪止损：初始止损使用 2 倍 ATR，当盈利超过 1 倍 ATR 后切换为追踪止损。

**练习 5**：讨论在实际交易中，为什么通常使用半 Kelly 而非全 Kelly。使用蒙特卡洛模拟比较全 Kelly 和半 Kelly 的资金曲线特征。

### 6.8.6 练习题参考答案

**练习 1 参考答案**：

VaR 不满足次可加性的例子：

考虑两个独立的资产 A 和 B，各投资 100 万。

- 资产 A：95% VaR = 50 万（即 95% 概率损失不超过 50 万）
- 资产 B：95% VaR = 50 万

如果 VaR 满足次可加性，则 $\text{VaR}(A+B) \leq \text{VaR}(A) + \text{VaR}(B) = 100$ 万。

但由于 A 和 B 独立，联合损失超过 100 万的概率为 $0.05 \times 0.05 = 0.0025$，远小于 5%。因此 $\text{VaR}(A+B)$ 可能只有 70 万（小于 100 万），此时次可加性成立。

但考虑另一种情况：两个资产高度相关且都有厚尾分布。每个资产有 4% 的概率损失 100 万，1% 的概率损失 200 万。则：
- 单个资产 95% VaR = 100 万
- 组合 95% VaR = 200 万（因为联合损失 200 万的概率约为 1%）

此时 $\text{VaR}(A+B) = 200 > 100 + 100$，违反次可加性。

CVaR 总是满足次可加性，因为它考虑了整个尾部的平均损失。

**练习 2 参考答案**：

```python
import yfinance as yf
import numpy as np

symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
weights = [0.25, 0.25, 0.2, 0.15, 0.15]

data = {}
for s in symbols:
    t = yf.Ticker(s)
    df = t.history(start='2020-01-01', end='2024-12-31')
    data[s] = df['Close'].pct_change()

returns_df = pd.DataFrame(data).dropna()

# 加权组合收益
port_returns = sum(returns_df[s] * w for s, w in zip(symbols, weights))

var_calc = VaRCalculator(port_returns, portfolio_value=1000000)

for conf in [0.95, 0.99]:
    print(f"\n--- 置信水平 {conf:.0%} ---")
    var_calc.compare_methods(conf)
```

**练习 3 参考答案**：

连续版 Kelly 推导：

最大化对数期望财富增长率：

$$
\max_f E[\ln(1 + fR)] = E[\ln(1 + fR)]
$$

对 $f$ 求导：

$$
\frac{d}{df} E[\ln(1 + fR)] = E\left[\frac{R}{1 + fR}\right] = 0
$$

当 $R$ 较小且 $f$ 较小时，$fR \ll 1$，近似为：

$$
E[R - fR^2] = 0 \implies f^* = \frac{E[R]}{E[R^2]} \approx \frac{\mu}{\mu^2 + \sigma^2} \approx \frac{\mu}{\sigma^2}
$$

（当 $\mu \ll \sigma$ 时，$\mu^2$ 可以忽略）

对于 $R \sim N(0.001, 0.02^2)$：

$$
f^* = \frac{0.001}{0.02^2} = \frac{0.001}{0.0004} = 2.5 = 250\%
$$

这意味着 Kelly 建议使用 250% 的杠杆。半 Kelly 为 125%。

**练习 4 参考答案**：

```python
def dynamic_stop_loss(prices, atr_period=14, atr_multiplier=2.0,
                       profit_threshold=1.0, trailing_pct=0.10):
    """
    动态止损：ATR止损 -> 追踪止损

    参数:
        profit_threshold: 盈利超过此倍数ATR后切换为追踪止损
    """
    high = prices['High']
    low = prices['Low']
    close = prices['Close']

    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_period).mean()

    stop_prices = pd.Series(index=prices.index, dtype=float)
    entry_price = close.iloc[0]
    mode = 'ATR'  # 初始模式
    peak = entry_price

    for i in range(len(prices)):
        price = close.iloc[i]
        current_atr = atr.iloc[i]

        if mode == 'ATR':
            stop = entry_price - atr_multiplier * current_atr
            # 检查是否切换
            if price - entry_price > profit_threshold * current_atr:
                mode = 'Trailing'
                peak = price
                stop = peak * (1 - trailing_pct)
        else:  # Trailing
            if price > peak:
                peak = price
            stop = peak * (1 - trailing_pct)

        stop_prices.iloc[i] = stop

    return stop_prices
```

**练习 5 参考答案**：

```python
def compare_kelly_simulations(n_simulations=1000, n_periods=252,
                               win_rate=0.55, avg_win=1.0, avg_loss=1.0):
    """比较全 Kelly 和半 Kelly"""
    b = avg_win / avg_loss
    kelly_full = (win_rate * b - (1 - win_rate)) / b
    kelly_half = kelly_full / 2

    results = {'full': [], 'half': []}

    for _ in range(n_simulations):
        # 全 Kelly
        wealth_full = [1.0]
        wealth_half = [1.0]

        for _ in range(n_periods):
            # 模拟交易
            if np.random.random() < win_rate:
                ret = avg_win
            else:
                ret = -avg_loss

            wealth_full.append(wealth_full[-1] * (1 + kelly_full * ret))
            wealth_half.append(wealth_half[-1] * (1 + kelly_half * ret))

        results['full'].append(wealth_full[-1])
        results['half'].append(wealth_half[-1])

    # 统计
    print(f"全 Kelly: 终值均值={np.mean(results['full']):.2f}, "
          f"中位数={np.median(results['full']):.2f}, "
          f"最小值={np.min(results['full']):.4f}")
    print(f"半 Kelly: 终值均值={np.mean(results['half']):.2f}, "
          f"中位数={np.median(results['half']):.2f}, "
          f"最小值={np.min(results['half']):.4f}")
```

---

## 6.9 完整实战项目：多策略组合系统

本节将前面学到的所有知识整合到一个完整的多策略组合系统中。这个系统包含数据获取、多策略信号生成、组合权重优化、风险控制和绩效报告等完整功能。

### 6.9.1 项目架构设计

```
多策略组合系统
├── data_module.py          # 数据获取与处理
├── strategies/
│   ├── trend_following.py  # 趋势跟踪策略
│   ├── mean_reversion.py   # 均值回归策略
│   └── factor_investing.py # 因子投资策略
├── portfolio.py            # 组合管理
├── risk_manager.py         # 风险管理
├── backtest_engine.py      # 回测引擎
├── performance.py          # 绩效分析
└── main.py                 # 主程序
```

### 6.9.2 完整 Python 代码

```python
"""
多策略组合系统 - 完整可运行代码
Module 6 实战项目

系统功能:
1. 数据获取模块
2. 多策略信号生成（趋势跟踪 + 均值回归 + 动量因子）
3. 组合权重优化
4. 风险控制模块
5. 回测引擎
6. 绩效报告生成
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. 数据获取模块
# ============================================================

class DataModule:
    """数据获取与处理模块"""

    def __init__(self):
        self.data_cache = {}

    def fetch_data(self, symbols, start_date, end_date):
        """
        获取多只股票数据

        参数:
            symbols: list, 股票代码列表
            start_date: str, 开始日期
            end_date: str, 结束日期
        返回:
            dict, {symbol: DataFrame}
        """
        import yfinance as yf

        data = {}
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=start_date, end=end_date)
                if len(df) > 200:
                    data[symbol] = df
                    print(f"  获取 {symbol}: {len(df)} 条记录")
            except Exception as e:
                print(f"  获取 {symbol} 失败: {e}")

        self.data_cache = data
        return data

    def get_prices(self):
        """获取收盘价 DataFrame"""
        prices = pd.DataFrame({s: df['Close'] for s, df in self.data_cache.items()})
        return prices.dropna()

    def get_volumes(self):
        """获取成交量 DataFrame"""
        volumes = pd.DataFrame({s: df['Volume'] for s, df in self.data_cache.items()})
        return volumes.dropna()

    def get_returns(self):
        """获取收益率 DataFrame"""
        prices = self.get_prices()
        return prices.pct_change().dropna()


# ============================================================
# 2. 多策略信号生成
# ============================================================

class TrendFollowingStrategy:
    """趋势跟踪策略"""

    def __init__(self, fast_period=20, slow_period=50):
        self.fast_period = fast_period
        self.slow_period = slow_period

    def generate_signals(self, prices):
        """
        生成趋势跟踪信号

        返回:
            DataFrame, 信号矩阵 (1=做多, -1=做空, 0=空仓)
        """
        signals = pd.DataFrame(index=prices.index, columns=prices.columns)

        for col in prices.columns:
            sma_fast = prices[col].rolling(self.fast_period).mean()
            sma_slow = prices[col].rolling(self.slow_period).mean()
            signals[col] = 0
            signals.loc[sma_fast > sma_slow, col] = 1
            signals.loc[sma_fast < sma_slow, col] = -1

        return signals.fillna(0)


class MeanReversionStrategy:
    """均值回归策略"""

    def __init__(self, rsi_period=14, overbought=70, oversold=30):
        self.rsi_period = rsi_period
        self.overbought = overbought
        self.oversold = oversold

    def generate_signals(self, prices):
        """生成均值回归信号"""
        signals = pd.DataFrame(index=prices.index, columns=prices.columns)

        for col in prices.columns:
            delta = prices[col].diff()
            gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))

            signals[col] = 0
            signals.loc[rsi < self.oversold, col] = 1
            signals.loc[rsi > self.overbought, col] = -1

        return signals.fillna(0)


class MomentumFactorStrategy:
    """动量因子策略"""

    def __init__(self, lookback=252, top_n=5):
        self.lookback = lookback
        self.top_n = top_n

    def generate_signals(self, prices):
        """生成动量因子信号"""
        signals = pd.DataFrame(index=prices.index, columns=prices.columns)

        for date in prices.index:
            if date < prices.index[self.lookback]:
                continue

            past_prices = prices.loc[:date]
            if len(past_prices) < self.lookback:
                continue

            momentum = past_prices.iloc[-self.lookback:].pct_change().sum()

            # 排名选股
            ranked = momentum.rank(ascending=False)
            signals.loc[date] = 0
            for col in ranked.nlargest(self.top_n).index:
                signals.loc[date, col] = 1

        return signals.fillna(0)


class MultiStrategySignalGenerator:
    """多策略信号生成器"""

    def __init__(self):
        self.strategies = {
            'trend': TrendFollowingStrategy(fast_period=20, slow_period=50),
            'mean_reversion': MeanReversionStrategy(rsi_period=14),
            'momentum': MomentumFactorStrategy(lookback=252, top_n=5)
        }
        self.strategy_weights = {'trend': 0.4, 'mean_reversion': 0.3, 'momentum': 0.3}

    def generate_combined_signals(self, prices):
        """
        生成组合信号

        参数:
            prices: DataFrame, 价格数据
        返回:
            DataFrame, 组合信号
        """
        all_signals = {}

        for name, strategy in self.strategies.items():
            all_signals[name] = strategy.generate_signals(prices)
            print(f"  生成 {name} 策略信号完成")

        # 加权组合
        combined = pd.DataFrame(0, index=prices.index, columns=prices.columns)
        for name, signals in all_signals.items():
            combined += signals * self.strategy_weights[name]

        return combined, all_signals


# ============================================================
# 3. 组合权重优化
# ============================================================

class PortfolioOptimizer:
    """组合权重优化器"""

    @staticmethod
    def equal_weight(n_assets):
        """等权"""
        return np.ones(n_assets) / n_assets

    @staticmethod
    def min_variance(cov_matrix):
        """最小方差组合"""
        n = cov_matrix.shape[0]
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n)]
        w0 = np.ones(n) / n

        result = minimize(
            lambda w: w @ cov_matrix @ w,
            w0, method='SLSQP',
            bounds=bounds, constraints=constraints
        )
        return result.x if result.success else np.ones(n) / n

    @staticmethod
    def max_sharpe(expected_returns, cov_matrix, risk_free=0.03/252):
        """最大化夏普比率组合"""
        n = len(expected_returns)
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n)]
        w0 = np.ones(n) / n

        def neg_sharpe(w):
            port_ret = w @ expected_returns
            port_vol = np.sqrt(w @ cov_matrix @ w)
            return -(port_ret - risk_free) / port_vol if port_vol > 0 else 0

        result = minimize(neg_sharpe, w0, method='SLSQP',
                          bounds=bounds, constraints=constraints)
        return result.x if result.success else np.ones(n) / n


# ============================================================
# 4. 风险控制模块
# ============================================================

class RiskManager:
    """风险管理模块"""

    def __init__(self, max_position=0.25, max_drawdown=0.15,
                 max_daily_loss=0.03, var_limit=0.02):
        self.max_position = max_position
        self.max_drawdown = max_drawdown
        self.max_daily_loss = max_daily_loss
        self.var_limit = var_limit

    def check_position_limit(self, weights):
        """检查仓位限制"""
        violations = []
        for i, w in enumerate(weights):
            if w > self.max_position:
                violations.append(f"资产 {i}: 仓位 {w:.2%} > 限制 {self.max_position:.2%}")
        return violations

    def check_drawdown(self, equity_curve):
        """检查回撤限制"""
        cummax = equity_curve.cummax()
        drawdown = (equity_curve - cummax) / cummax
        current_dd = drawdown.iloc[-1]

        if current_dd < -self.max_drawdown:
            return False, current_dd
        return True, current_dd

    def calculate_var(self, returns, confidence=0.95):
        """计算 VaR"""
        return np.percentile(returns, (1 - confidence) * 100)

    def apply_risk_controls(self, signals, returns, equity_curve):
        """
        应用风险控制

        返回:
            DataFrame, 风险控制后的信号
        """
        controlled_signals = signals.copy()

        # 仓位限制
        for date in controlled_signals.index:
            row = controlled_signals.loc[date]
            total_exposure = row.abs().sum()
            if total_exposure > 1:
                controlled_signals.loc[date] = row / total_exposure

        # 回撤控制
        is_ok, dd = self.check_drawdown(equity_curve)
        if not is_ok:
            print(f"  [风控] 回撤 {dd:.2%} 超过限制，减仓50%")
            controlled_signals *= 0.5

        return controlled_signals


# ============================================================
# 5. 回测引擎
# ============================================================

class BacktestEngine:
    """回测引擎"""

    def __init__(self, initial_capital=100000, commission=0.001):
        self.initial_capital = initial_capital
        self.commission = commission

    def run(self, prices, signals):
        """
        运行回测

        参数:
            prices: DataFrame, 价格数据
            signals: DataFrame, 信号矩阵
        返回:
            dict, 回测结果
        """
        returns = prices.pct_change()
        n_assets = len(prices.columns)

        # 策略收益（等权分配信号）
        signal_strength = signals.div(signals.abs().sum(axis=1).replace(0, 1), axis=0)
        strategy_returns = (signal_strength.shift(1) * returns).sum(axis=1) / n_assets

        # 交易成本
        trades = signals.diff().abs().sum(axis=1)
        trade_costs = trades * self.commission / n_assets

        # 净收益
        net_returns = strategy_returns - trade_costs

        # 资金曲线
        equity_curve = self.initial_capital * (1 + net_returns).cumprod()

        # 基准（等权买入持有）
        benchmark_returns = returns.mean(axis=1)
        benchmark_curve = self.initial_capital * (1 + benchmark_returns).cumprod()

        return {
            'strategy_returns': net_returns,
            'benchmark_returns': benchmark_returns,
            'equity_curve': equity_curve,
            'benchmark_curve': benchmark_curve,
            'signals': signals
        }


# ============================================================
# 6. 绩效报告生成
# ============================================================

class PerformanceReporter:
    """绩效报告生成器"""

    @staticmethod
    def generate_full_report(results, prices):
        """生成完整绩效报告"""
        strat_ret = results['strategy_returns']
        bench_ret = results['benchmark_returns']
        equity = results['equity_curve']

        print(f"\n{'='*60}")
        print("多策略组合系统 - 绩效报告")
        print(f"{'='*60}")

        # 收益指标
        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        bench_total = results['benchmark_curve'].iloc[-1] / results['benchmark_curve'].iloc[0] - 1
        n_years = len(strat_ret) / 252
        annual_ret = (1 + total_return) ** (1 / n_years) - 1
        bench_annual = (1 + bench_total) ** (1 / n_years) - 1

        print(f"\n--- 收益指标 ---")
        print(f"总收益率:       {total_return:>10.2%}  (基准: {bench_total:.2%})")
        print(f"年化收益率:     {annual_ret:>10.2%}  (基准: {bench_annual:.2%})")
        print(f"超额收益:       {total_return - bench_total:>10.2%}")

        # 风险指标
        annual_vol = strat_ret.std() * np.sqrt(252)
        bench_vol = bench_ret.std() * np.sqrt(252)
        cummax = equity.cummax()
        max_dd = ((equity - cummax) / cummax).min()

        print(f"\n--- 风险指标 ---")
        print(f"年化波动率:     {annual_vol:>10.2%}  (基准: {bench_vol:.2%})")
        print(f"最大回撤:       {max_dd:>10.2%}")

        # 风险调整收益
        sharpe = (annual_ret - 0.03) / annual_vol if annual_vol > 0 else 0
        bench_sharpe = (bench_annual - 0.03) / bench_vol if bench_vol > 0 else 0
        sortino = (annual_ret - 0.03) / (strat_ret[strat_ret < 0].std() * np.sqrt(252))
        calmar = annual_ret / abs(max_dd) if max_dd != 0 else 0

        print(f"\n--- 风险调整收益 ---")
        print(f"Sharpe Ratio:   {sharpe:>10.2f}  (基准: {bench_sharpe:.2f})")
        print(f"Sortino Ratio:  {sortino:>10.2f}")
        print(f"Calmar Ratio:   {calmar:>10.2f}")

        # 交易统计
        signals = results['signals']
        total_trades = (signals.diff().abs() > 0).sum().sum()
        win_days = (strat_ret > 0).sum()
        win_rate = win_days / len(strat_ret)

        print(f"\n--- 交易统计 ---")
        print(f"总交易次数:     {total_trades:>10d}")
        print(f"日胜率:         {win_rate:>10.2%}")

        return {
            'total_return': total_return,
            'annual_return': annual_ret,
            'sharpe': sharpe,
            'max_drawdown': max_dd,
            'win_rate': win_rate
        }

    @staticmethod
    def plot_results(results):
        """绘制回测结果"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

        # 资金曲线
        ax1 = axes[0]
        ax1.plot(results['equity_curve'].index, results['equity_curve'],
                 label='多策略组合', color='blue', linewidth=1)
        ax1.plot(results['benchmark_curve'].index, results['benchmark_curve'],
                 label='等权基准', color='gray', linewidth=0.8)
        ax1.set_title('资金曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylabel('资金')

        # 回撤
        ax2 = axes[1]
        cummax = results['equity_curve'].cummax()
        drawdown = (results['equity_curve'] - cummax) / cummax * 100
        ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax2.set_title('回撤 (%)')
        ax2.grid(True, alpha=0.3)

        # 滚动夏普
        ax3 = axes[2]
        rolling_sharpe = (results['strategy_returns'].rolling(252).mean() - 0.03/252) / \
                         results['strategy_returns'].rolling(252).std() * np.sqrt(252)
        ax3.plot(rolling_sharpe.index, rolling_sharpe, color='purple', linewidth=0.8)
        ax3.axhline(y=0, color='black', linewidth=0.5)
        ax3.set_title('滚动年化夏普比率')
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


# ============================================================
# 7. 主程序
# ============================================================

def main():
    """主程序：运行多策略组合系统"""

    print("=" * 60)
    print("多策略组合系统 - Module 6 实战项目")
    print("=" * 60)

    # 1. 数据获取
    print("\n[1/6] 获取数据...")
    data_module = DataModule()
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'JPM',
               'JNJ', 'XOM', 'PG', 'NVDA', 'META']
    data = data_module.fetch_data(symbols, '2020-01-01', '2024-12-31')
    prices = data_module.get_prices()
    print(f"  获取 {len(prices.columns)} 只股票, {len(prices)} 个交易日")

    # 2. 信号生成
    print("\n[2/6] 生成多策略信号...")
    signal_gen = MultiStrategySignalGenerator()
    combined_signals, all_signals = signal_gen.generate_combined_signals(prices)

    # 3. 风险控制
    print("\n[3/6] 应用风险控制...")
    risk_mgr = RiskManager(max_position=0.25, max_drawdown=0.15)
    # 初始化 equity curve 用于风控
    returns = prices.pct_change()
    signal_strength = combined_signals.div(combined_signals.abs().sum(axis=1).replace(0, 1), axis=0)
    initial_equity = (signal_strength.shift(1) * returns).sum(axis=1) / len(prices.columns)
    equity = 100000 * (1 + initial_equity.fillna(0)).cumprod()
    controlled_signals = risk_mgr.apply_risk_controls(combined_signals, returns, equity)

    # 4. 回测
    print("\n[4/6] 运行回测...")
    engine = BacktestEngine(initial_capital=100000, commission=0.001)
    results = engine.run(prices, controlled_signals)

    # 5. 绩效报告
    print("\n[5/6] 生成绩效报告...")
    reporter = PerformanceReporter()
    metrics = reporter.generate_full_report(results, prices)

    # 6. 绘图
    print("\n[6/6] 绘制结果图表...")
    fig = reporter.plot_results(results)
    plt.savefig('multi_strategy_results.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "=" * 60)
    print("系统运行完成!")
    print("=" * 60)

    return results, metrics


if __name__ == "__main__":
    results, metrics = main()
```

### 6.9.3 练习题

**练习 1**：扩展多策略组合系统，添加一个配对交易策略模块。要求能够自动筛选协整交易对并生成信号。

**练习 2**：实现策略权重动态调整功能：根据每个策略近期的夏普比率动态调整策略权重（动量加权）。

**练习 3**：为系统添加更完善的风险控制模块，包括：
- 单日亏损限制（超过 3% 暂停交易）
- VaR 限制（超过 2% 减仓）
- 相关性控制（持仓间相关系数不超过 0.7）

**练习 4**：使用 Walk-Forward 方法验证多策略系统的鲁棒性，比较样本内和样本外的表现差异。

**练习 5**：将系统扩展为支持多标的同时交易，实现真正的投资组合管理（而非单一标的）。

### 6.9.4 练习题参考答案

**练习 1 参考答案**：

```python
class PairsTradingModule:
    """配对交易模块"""

    def __init__(self, lookback=60, entry_z=2.0, exit_z=0.5):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def find_pairs(self, prices, min_pvalue=0.05):
        """筛选协整交易对"""
        from statsmodels.tsa.stattools import coint
        pairs = []
        cols = prices.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                _, pval, _ = coint(prices[cols[i]], prices[cols[j]])
                if pval < min_pvalue:
                    pairs.append((cols[i], cols[j], pval))
        return pairs

    def generate_signals(self, prices, pairs):
        """生成配对交易信号"""
        signals = pd.DataFrame(0, index=prices.index, columns=prices.columns)

        for s1, s2, _ in pairs:
            spread = prices[s1] - prices[s2]
            zscore = (spread - spread.rolling(self.lookback).mean()) / \
                     spread.rolling(self.lookback).std()

            signals.loc[zscore < -self.entry_z, s1] = 1
            signals.loc[zscore > self.entry_z, s1] = -1
            signals.loc[zscore < -self.entry_z, s2] = -1
            signals.loc[zscore > self.entry_z, s2] = 1

        return signals.fillna(0)
```

**练习 2 参考答案**：

```python
class DynamicWeightAdjuster:
    """动态策略权重调整"""

    def __init__(self, lookback=252):
        self.lookback = lookback

    def adjust_weights(self, strategy_returns, base_weights):
        """根据近期夏普比率动态调整权重"""
        adjusted = {}
        for name, base_w in base_weights.items():
            ret = strategy_returns[name]
            if len(ret) >= self.lookback:
                recent = ret.iloc[-self.lookback:]
                sharpe = (recent.mean() * 252 - 0.03) / (recent.std() * np.sqrt(252))
                # 使用 sigmoid 映射到 [0.5, 1.5] 范围
                scale = 1 / (1 + np.exp(-sharpe))
                adjusted[name] = base_w * (0.5 + scale)
            else:
                adjusted[name] = base_w

        # 归一化
        total = sum(adjusted.values())
        return {k: v/total for k, v in adjusted.items()}
```

**练习 3-5 参考答案**：

由于篇幅限制，这里给出关键思路：

**练习 3**：在 RiskManager 中添加 `check_daily_loss` 和 `check_var` 方法，在 `apply_risk_controls` 中依次检查所有风控条件。

**练习 4**：将数据分为训练集和测试集，在训练集上优化策略参数和权重，在测试集上验证。

**练习 5**：修改 BacktestEngine，支持多标的独立持仓管理，每个标的根据信号强度分配资金。

---

## 模块总结

Module 6 是 CQF 课程中最具实战价值的模块。我们系统学习了：

1. **量化交易概述**：理解了量化交易的本质、策略分类和系统架构
2. **趋势跟踪策略**：掌握了 SMA 交叉、MACD、布林带突破、唐奇安通道等经典策略
3. **均值回归策略**：学习了 ADF 检验、OU 过程、RSI 等核心工具
4. **统计套利**：深入理解了协整理论、配对交易和多腿套利
5. **因子投资**：从 CAPM 到多因子模型，掌握了因子分析和组合构建
6. **回测框架**：学会了使用 Backtrader 和自建回测系统，理解了常见偏差
7. **绩效评估**：掌握了完整的绩效指标体系
8. **风险管理**：学会了 VaR、压力测试、仓位管理和止损策略
9. **实战项目**：整合所有知识构建了多策略组合系统

**下一步学习建议**：
- 在真实数据上反复练习每个策略
- 尝试将不同策略组合，寻找最优配置
- 关注交易成本的精确建模
- 持续学习新的量化方法和工具
- 在模拟盘上验证策略后再考虑实盘

---

> **版权声明**：本教程为 CQF 自学系列的一部分，仅供学习参考。
> **推荐阅读**：
> - "Advances in Financial Machine Learning" by Marcos Lopez de Prado
> - "Quantitative Trading" by Ernest Chan
> - "Algorithmic Trading" by Ernie Chan
> - "The Man Who Solved the Market" by Gregory Zuckerman
