# CQF自学教程：Module 1 & Module 2

> **Certificate in Quantitative Finance (CQF) 自学教程**
> 侧重量化交易策略开发 | Python 3 | NumPy / Pandas / Matplotlib / SciPy

---

# 目录

- [Module 1: Python与量化编程基础](#module-1-python与量化编程基础)
  - [1.1 NumPy核心](#11-numpy核心)
  - [1.2 Pandas金融数据处理](#12-pandas金融数据处理)
  - [1.3 金融数据可视化](#13-金融数据可视化)
  - [1.4 面向对象编程在量化中的应用](#14-面向对象编程在量化中的应用)
- [Module 2: 随机微积分与衍生品定价](#module-2-随机微积分与衍生品定价)
  - [2.1 概率论基础回顾](#21-概率论基础回顾)
  - [2.2 随机过程](#22-随机过程)
  - [2.3 随机微积分](#23-随机微积分)
  - [2.4 Black-Scholes模型](#24-black-scholes模型)
  - [2.5 二叉树模型](#25-二叉树模型)
  - [2.6 隐含波动率](#26-隐含波动率)

---

# Module 1: Python与量化编程基础

> Module 1 是整个CQF课程的编程基础。在量化金融中，Python是最主流的编程语言，而NumPy、Pandas和Matplotlib构成了量化分析的核心工具链。本模块将从底层原理出发，系统讲解这些工具在金融场景中的应用，并引入面向对象编程思想来构建可复用的量化框架。

---

## 1.1 NumPy核心

### 1.1.1 数组创建与操作

#### 概念讲解

NumPy（Numerical Python）是Python科学计算的基础库。在量化金融中，几乎所有数值计算都基于NumPy数组。与Python原生列表相比，NumPy数组具有以下核心优势：

1. **内存效率高**：NumPy数组在内存中连续存储，Python列表存储的是对象引用，每个引用额外占用8字节
2. **计算速度快**：底层使用C语言实现，支持SIMD（单指令多数据）向量化运算
3. **广播机制**：不同形状的数组之间可以直接运算，无需显式循环
4. **丰富的线性代数支持**：矩阵运算、特征值分解、SVD等，底层调用BLAS/LAPACK

**NumPy数组的核心属性**：

| 属性 | 说明 | 示例 |
|------|------|------|
| `ndim` | 数组的维度（秩） | `arr.ndim` -> 2 |
| `shape` | 各维度的大小，元组形式 | `arr.shape` -> (3, 4) |
| `size` | 元素总数 | `arr.size` -> 12 |
| `dtype` | 数据类型 | `arr.dtype` -> float64 |
| `itemsize` | 每个元素的字节大小 | `arr.itemsize` -> 8 |
| `strides` | 各维度步长（字节） | 高级用法，用于内存视图 |

**数组维度说明**：
- **1D数组**：一维向量，如 `[1, 2, 3]`，shape为 `(3,)`。在金融中表示单只股票的时间序列
- **2D数组**：矩阵，如 `[[1, 2], [3, 4]]`，shape为 `(2, 2)`。在金融中表示多只股票的截面数据或面板数据
- **3D数组**：三维张量，shape为 `(T, N, K)`。在金融中表示T个时间步、N只资产、K个特征的因子数据

**内存布局**：NumPy数组支持两种内存布局：
- **C order（行优先，默认）**：`arr[0, 0], arr[0, 1], arr[1, 0], arr[1, 1]` 相邻存储
- **Fortran order（列优先）**：`arr[0, 0], arr[1, 0], arr[0, 1], arr[1, 1]` 相邻存储

```python
import numpy as np

# ============================================================
# 1. 数组创建的多种方式
# ============================================================

# 从Python列表创建
arr1d = np.array([1, 2, 3, 4, 5])
print("1D数组:", arr1d)
print("  shape:", arr1d.shape)       # (5,)
print("  ndim:", arr1d.ndim)         # 1
print("  dtype:", arr1d.dtype)       # int64
print("  size:", arr1d.size)         # 5
print("  itemsize:", arr1d.itemsize) # 8 bytes (int64)

# 创建2D数组（矩阵）
arr2d = np.array([[1, 2, 3],
                   [4, 5, 6]])
print("\n2D数组:\n", arr2d)
print("  shape:", arr2d.shape)       # (2, 3)
print("  ndim:", arr2d.ndim)         # 2

# 创建3D数组（例如：5天 x 10只股票 x 3个特征）
arr3d = np.random.randn(5, 10, 3)
print("\n3D数组 shape:", arr3d.shape)  # (5, 10, 3)
print("  含义: 5个交易日, 10只股票, 3个特征(开盘/收盘/成交量)")

# ============================================================
# 2. 特殊数组创建
# ============================================================

# 全零数组（常用于初始化累积量）
zeros = np.zeros((3, 4))
print("\n全零数组:\n", zeros)

# 全一数组
ones = np.ones((2, 3))
print("\n全一数组:\n", ones)

# 单位矩阵（线性代数中常用，协方差矩阵求逆等）
eye = np.eye(4)
print("\n单位矩阵:\n", eye)

# 等差数列（模拟时间序列的日期索引）
dates_idx = np.arange(0, 10, 1)       # [0, 1, 2, ..., 9]
print("\n等差数列(日期索引):", dates_idx)

# 等间距数列（模拟价格区间）
price_levels = np.linspace(100, 200, 10)  # 从100到200均匀取10个点
print("等间距数列(价格区间):", price_levels)

# 对角矩阵（用于构建权重矩阵）
diag = np.diag([1, 2, 3, 4])
print("\n对角矩阵:\n", diag)

# 空数组（预分配内存后填充）
empty_arr = np.empty((3, 3))  # 未初始化，值随机
print("\n空数组(未初始化):\n", empty_arr)

# 全相似数组（full）
full_arr = np.full((2, 3), fill_value=100.0)
print("\n全100数组:\n", full_arr)

# ============================================================
# 3. 数据类型控制（dtype）
# ============================================================

# 金融计算中常用float64保证精度
prices_float64 = np.array([100.5, 101.2, 99.8], dtype=np.float64)
print("\nfloat64数组:", prices_float64)
print("  精度: ~15-17位有效数字")

# 使用float32节省内存（大规模回测时有用，精度~6-9位）
prices_float32 = np.array([100.5, 101.2, 99.8], dtype=np.float32)
print("float32数组:", prices_float32)
print("  float64内存:", prices_float64.nbytes, "bytes")
print("  float32内存:", prices_float32.nbytes, "bytes")
print("  节省比例:", 1 - prices_float32.nbytes / prices_float64.nbytes)

# bool类型（用于生成交易信号）
signal = np.array([True, False, True, True, False], dtype=np.bool_)
print("\n交易信号(bool):", signal)

# 复数类型（傅里叶变换等高级信号处理）
complex_arr = np.array([1+2j, 3+4j])
print("复数数组:", complex_arr)

# ============================================================
# 4. 数组索引与切片
# ============================================================

# 生成模拟股票数据：20天 x 5只股票
np.random.seed(42)
stock_data = np.random.randn(20, 5) * 2 + 100  # 均值100，标准差2
print("\n模拟股票数据 shape:", stock_data.shape)

# 基本索引：第1天所有股票
print("\n第1天数据:", stock_data[0])
# 第1只股票20天数据
print("第1只股票20天数据:", stock_data[:, 0])

# 切片：前5天数据
print("\n前5天数据:\n", stock_data[:5, :])
# 第2-4天，第1-3只股票
print("第2-4天，第1-3只股票:\n", stock_data[1:4, 0:3])

# 负索引：最后3天
print("\n最后3天:\n", stock_data[-3:, :])

# 步长切片：每隔一天取数据
print("隔天数据:\n", stock_data[::2, :])

# 布尔索引（选出价格大于102的所有数据）
mask = stock_data > 102
print("\n价格>102的数据:", stock_data[mask])

# 组合布尔条件
mask_combined = (stock_data > 99) & (stock_data < 101)
print("99<价格<101的数据数量:", stock_data[mask_combined].size)

# 花式索引（Fancy Indexing）——按指定索引取行
indices = [0, 2, 4]
print("\n第0、2、4天数据:\n", stock_data[indices])

# 花式索引取指定行和列
row_idx = [0, 1, 2]
col_idx = [1, 3]
print("指定行列:\n", stock_data[row_idx][:, col_idx])

# ============================================================
# 5. 数组形状变换
# ============================================================

arr = np.arange(12)
print("\n原始数组:", arr)
print("reshape为(3,4):\n", arr.reshape(3, 4))
print("reshape为(4,3):\n", arr.reshape(4, 3))
print("reshape为(2,2,3):\n", arr.reshape(2, 2, 3))

# 使用-1自动推断维度
print("reshape为(-1, 4):\n", arr.reshape(-1, 4))  # 自动推断行数

# transpose：转置（2D）
matrix = np.array([[1, 2, 3], [4, 5, 6]])
print("\n原始矩阵:\n", matrix)
print("转置后:\n", matrix.T)

# transpose：高维转置（3D）
arr3d = np.arange(24).reshape(2, 3, 4)
print("\n3D数组原始shape:", arr3d.shape)
print("转置(1,0,2)后shape:", arr3d.transpose(1, 0, 2).shape)

# flatten vs ravel
arr2d = np.array([[1, 2], [3, 4]])
flat = arr2d.flatten()   # 创建副本（新内存）
rav = arr2d.ravel()      # 创建视图（共享内存）
print("\nflatten (副本):", flat)
print("ravel (视图):", rav)
rav[0] = 999
print("修改ravel后原数组:", arr2d[0, 0])  # 999，因为共享内存

# np.newaxis 增加维度
arr1d = np.array([1, 2, 3])
print("\n原始shape:", arr1d.shape)           # (3,)
print("增加列维度:", arr1d[:, np.newaxis].shape)  # (3, 1)
print("增加行维度:", arr1d[np.newaxis, :].shape)  # (1, 3)

# squeeze 去除大小为1的维度
arr_squeeze = np.array([[[1, 2, 3]]])
print("\n原始shape:", arr_squeeze.shape)     # (1, 1, 3)
print("squeeze后:", arr_squeeze.squeeze().shape)  # (3,)

# ============================================================
# 6. 数组运算（逐元素运算）
# ============================================================

a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

print("\n逐元素运算:")
print("a + b =", a + b)       # [11, 22, 33, 44]
print("a * b =", a * b)       # [10, 40, 90, 160]
print("a ** 2 =", a ** 2)     # [1, 4, 9, 16]
print("a / b =", a / b)       # [0.1, 0.1, 0.1, 0.1]
print("np.sqrt(a) =", np.sqrt(a))

print("\n统计函数:")
print("mean:", np.mean(a))           # 2.5
print("std:", np.std(a))             # 1.118
print("var:", np.var(a))             # 1.25
print("min:", np.min(a))             # 1
print("max:", np.max(a))             # 4
print("argmin:", np.argmin(a))       # 0（最小值的索引）
print("argmax:", np.argmax(a))       # 3
print("cumsum:", np.cumsum(a))       # [1, 3, 6, 10]
print("cumprod:", np.cumprod(a))     # [1, 2, 6, 24]

# 按轴计算
matrix = np.array([[1, 2, 3], [4, 5, 6]])
print("\n矩阵:\n", matrix)
print("按行求和(axis=1):", matrix.sum(axis=1))  # [6, 15]
print("按列求和(axis=0):", matrix.sum(axis=0))  # [5, 7, 9]
print("按行求均值:", matrix.mean(axis=1))

# ============================================================
# 7. 金融应用：计算收益率
# ============================================================

prices = np.array([100, 102, 101, 103, 105, 104, 106, 108, 107, 110])

# 简单收益率（算术收益率）
simple_returns = np.diff(prices) / prices[:-1]
print("\n价格序列:", prices)
print("简单收益率:", np.round(simple_returns, 4))

# 对数收益率（连续复利收益率）
log_returns = np.diff(np.log(prices))
print("对数收益率:", np.round(log_returns, 4))

# 累积简单收益率 vs 累积对数收益率
cum_simple = np.cumprod(1 + simple_returns) * prices[0]
cum_log = prices[0] * np.exp(np.cumsum(log_returns))
print("\n累积简单收益率还原:", np.round(cum_simple, 2))
print("累积对数收益率还原:", np.round(cum_log, 2))

# 年化收益率和波动率
annual_return = log_returns.mean() * 252
annual_vol = log_returns.std() * np.sqrt(252)
print(f"\n年化收益率: {annual_return:.4f}")
print(f"年化波动率: {annual_vol:.4f}")
print(f"夏普比率(假设无风险利率3%): {(annual_return - 0.03) / annual_vol:.4f}")
```

### 1.1.2 广播机制（Broadcasting）详解

#### 概念讲解

广播是NumPy最强大的特性之一。当两个数组的形状不完全相同时，NumPy会自动"扩展"较小的数组，使其形状匹配，然后执行逐元素运算。这避免了显式复制数据，极大地提高了内存效率和计算速度。

**广播的三条规则**：

1. **维度补齐**：如果两个数组的维度数（ndim）不同，较小维度数的数组会在左侧补1，直到两个数组的维度数相同
2. **维度扩展**：如果两个数组在某个维度上的大小不同，大小为1的维度会被"拉伸"（逻辑上复制）以匹配另一个数组的大小
3. **不兼容报错**：如果两个数组在某个维度上的大小既不相同也不为1，则抛出 `ValueError`

**广播可视化示例**：

```
示例1: (4, 3) 与 (3,) 运算
  (4, 3)  与  (3,)  ->  补齐为 (4, 3) 与 (1, 3) -> 扩展为 (4, 3) 与 (4, 3)
  1D数组沿axis=0方向复制4行

示例2: (4, 1) 与 (1, 3) 运算
  (4, 1)  与  (1, 3)  ->  扩展为 (4, 3) 与 (4, 3)
  两个数组分别沿不同方向扩展，结果为外积效果

示例3: (3, 4, 5) 与 (4, 1) 运算
  (3, 4, 5) 与 (4, 1) -> 补齐为 (3, 4, 5) 与 (1, 4, 1) -> 扩展为 (3, 4, 5)
```

**广播的金融应用场景**：
- 标量与数组运算：价格乘以涨跌幅
- 行向量与矩阵运算：每只股票减去其均值（去中心化）
- 列向量与矩阵运算：每行减去行均值
- 权重向量与收益矩阵运算：计算组合收益

```python
import numpy as np

# ============================================================
# 1. 标量与数组的广播
# ============================================================

prices = np.array([100, 102, 98, 105, 103])
print("原始价格:", prices)

# 涨10%
print("涨10%:", prices * 1.1)

# 去中心化（减去均值）
print("去中心化:", prices - np.mean(prices))

# 标准化（z-score）
print("标准化:", (prices - np.mean(prices)) / np.std(prices))

# ============================================================
# 2. 1D数组与2D数组的广播（行广播）
# ============================================================

np.random.seed(42)
returns = np.random.randn(10, 5) * 0.02  # shape: (10, 5) - 10天5只股票
stock_means = returns.mean(axis=0)       # shape: (5,) - 每只股票的均值

print("\n收益率矩阵 shape:", returns.shape)
print("各股票均值 shape:", stock_means.shape)

# (10, 5) - (5,) -> (10, 5) - (10, 5)  行广播
demeaned = returns - stock_means
print("去均值后各列均值:", demeaned.mean(axis=0))  # 应接近0

# ============================================================
# 3. 列向量与2D数组的广播（列广播）
# ============================================================

daily_means = returns.mean(axis=1, keepdims=True)  # shape: (10, 1)
print("\n每日均值 shape:", daily_means.shape)

# (10, 5) - (10, 1) -> (10, 5) - (10, 5)  列广播
demeaned_daily = returns - daily_means
print("去每日均值后各行均值:", demeaned_daily.mean(axis=1))  # 应接近0

# ============================================================
# 4. 两个1D数组的外积广播
# ============================================================

a = np.array([1, 2, 3, 4, 5])     # shape: (5,)
b = np.array([[10], [20], [30]])   # shape: (3, 1)

# (5,) 与 (3, 1) 运算
# 补齐: (1, 5) 与 (3, 1)
# 扩展: (3, 5) 与 (3, 5)
result = a * b
print("\n外积广播结果 shape:", result.shape)
print(result)

# ============================================================
# 5. 金融应用：投资组合收益计算
# ============================================================

# 模拟252个交易日、5只资产的日收益率
daily_returns = np.random.randn(252, 5) * 0.02

# 投资组合权重
weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
print("\n权重:", weights)
print("权重和:", weights.sum())  # 应为1.0

# 方法1：矩阵乘法 @
portfolio_returns = daily_returns @ weights
print("组合日收益率 shape:", portfolio_returns.shape)

# 方法2：广播 + 逐元素乘法 + 求和
portfolio_returns_2 = (daily_returns * weights).sum(axis=1)
print("两种方法结果一致:", np.allclose(portfolio_returns, portfolio_returns_2))

# 组合统计
annual_return = portfolio_returns.mean() * 252
annual_vol = portfolio_returns.std() * np.sqrt(252)
sharpe = (annual_return - 0.03) / annual_vol  # 假设无风险利率3%
print(f"\n年化收益: {annual_return:.4f}")
print(f"年化波动: {annual_vol:.4f}")
print(f"夏普比率: {sharpe:.4f}")

# ============================================================
# 6. 金融应用：计算所有股票对的协方差
# ============================================================

# 去中心化
demeaned = daily_returns - daily_returns.mean(axis=0)

# 协方差矩阵 = (1/n) * X^T @ X
cov_matrix = (demeaned.T @ demeaned) / len(daily_returns)
print("\n协方差矩阵 shape:", cov_matrix.shape)

# 验证与np.cov一致
cov_np = np.cov(daily_returns, rowvar=False)
print("手动计算与np.cov一致:", np.allclose(cov_matrix, cov_np))

# ============================================================
# 7. 金融应用：多期限收益率计算
# ============================================================

# 模拟单只股票252天价格
np.random.seed(42)
log_rets = np.random.normal(0.0005, 0.02, 252)
prices = 100 * np.exp(np.cumsum(log_rets))

# 计算不同持有期的收益率
holding_periods = [1, 5, 10, 20, 60]  # 天
print("\n不同持有期收益率:")
for period in holding_periods:
    multi_period_returns = prices[period:] / prices[:-period] - 1
    print(f"  {period}天: 均值={multi_period_returns.mean():.4f}, "
          f"波动={multi_period_returns.std():.4f}")
```

### 1.1.3 向量化计算 vs 循环的性能对比

#### 概念讲解

在量化金融中，性能至关重要。回测一个策略可能需要处理数百万条记录，循环和向量化的性能差异可以达到100倍以上。理解向量化原理是写出高效量化代码的关键。

**为什么向量化更快？**

1. **C语言层面循环**：NumPy的向量化操作在C层面执行循环，避免了Python解释器的开销
2. **内存连续访问**：NumPy数组在内存中连续存储，CPU缓存利用率高
3. **SIMD指令**：现代CPU支持单指令多数据（SIMD），一条指令同时处理多个数据
4. **避免类型检查**：Python循环每次迭代都要检查类型，NumPy在编译时已确定类型

**向量化优化策略总结**：

| 场景 | 循环写法 | 向量化写法 | 加速比 |
|------|---------|-----------|--------|
| 逐元素运算 | `for i: result[i] = arr[i] * 2` | `result = arr * 2` | 100x+ |
| 条件判断 | `for i: if arr[i]>0: ...` | `np.where(arr > 0, ...)` | 50x+ |
| 移动平均 | `for i: ma[i] = mean(arr[i-w:i])` | cumsum技巧 | 200x+ |
| 矩阵运算 | `for i: for j: C[i,j] = sum(A[i,:]*B[:,j])` | `A @ B` | 1000x+ |
| 聚合统计 | `for col: mean(df[col])` | `df.mean(axis=0)` | 10x+ |

```python
import numpy as np
import time

# ============================================================
# 1. 基础性能对比：逐元素运算
# ============================================================

n = 1_000_000
np.random.seed(42)
prices = np.random.randn(n) * 50 + 100

# Python原生循环
start = time.time()
result_loop = np.empty(n)
for i in range(n):
    result_loop[i] = prices[i] * 1.0001 + 0.5
time_loop = time.time() - start

# NumPy向量化
start = time.time()
result_vec = prices * 1.0001 + 0.5
time_vec = time.time() - start

print(f"=== 逐元素运算 ===")
print(f"Python循环: {time_loop:.4f}s")
print(f"NumPy向量化: {time_vec:.6f}s")
print(f"加速比: {time_loop/time_vec:.1f}x")
print(f"结果一致: {np.allclose(result_loop, result_vec)}")

# ============================================================
# 2. 条件判断性能对比：np.where vs if-else循环
# ============================================================

# 生成交易信号：价格>均值买入，否则卖出
threshold = np.mean(prices)

start = time.time()
signals_loop = np.empty(n, dtype=np.int8)
for i in range(n):
    if prices[i] > threshold:
        signals_loop[i] = 1   # 买入
    else:
        signals_loop[i] = -1  # 卖出
time_loop = time.time() - start

start = time.time()
signals_vec = np.where(prices > threshold, 1, -1).astype(np.int8)
time_vec = time.time() - start

print(f"\n=== 条件判断 ===")
print(f"Python循环: {time_loop:.4f}s")
print(f"np.where: {time_vec:.6f}s")
print(f"加速比: {time_loop/time_vec:.1f}x")

# ============================================================
# 3. 移动平均的cumsum技巧（核心技巧）
# ============================================================

n_days, n_stocks, window = 2000, 500, 20
np.random.seed(42)
price_data = np.cumprod(1 + np.random.randn(n_days, n_stocks) * 0.02, axis=0) * 100

# 方法1：Python循环（极慢）
start = time.time()
ma_loop = np.full((n_days, n_stocks), np.nan)
for i in range(window - 1, n_days):
    for j in range(n_stocks):
        ma_loop[i, j] = price_data[i-window+1:i+1, j].mean()
time_loop = time.time() - start

# 方法2：cumsum向量化技巧
start = time.time()
cumsum = np.cumsum(price_data, axis=0)
# 关键公式：ma[i] = (cumsum[i] - cumsum[i-window]) / window
ma_vec = np.full_like(price_data, np.nan)
ma_vec[window-1:, :] = (cumsum[window-1:, :] - np.concatenate([
    np.zeros((1, n_stocks)), cumsum[:-window, :]
], axis=0)) / window
time_vec = time.time() - start

print(f"\n=== 移动平均 ({n_days}天 x {n_stocks}股票, 窗口={window}) ===")
print(f"Python循环: {time_loop:.2f}s")
print(f"cumsum向量化: {time_vec:.4f}s")
print(f"加速比: {time_loop/time_vec:.1f}x")
print(f"结果一致: {np.allclose(ma_loop[window-1:], ma_vec[window-1:], equal_nan=True)}")

# ============================================================
# 4. 矩阵运算性能对比
# ============================================================

m, n, k = 500, 500, 500
A = np.random.randn(m, n)
B = np.random.randn(n, k)

# Python三重循环（太慢，只测小规模）
small_A = np.random.randn(50, 50)
small_B = np.random.randn(50, 50)
start = time.time()
C_loop = np.zeros((50, 50))
for i in range(50):
    for j in range(50):
        for k_idx in range(50):
            C_loop[i, j] += small_A[i, k_idx] * small_B[k_idx, j]
time_loop = time.time() - start

# NumPy矩阵乘法
start = time.time()
C_vec = small_A @ small_B
time_vec = time.time() - start

print(f"\n=== 矩阵乘法 (50x50) ===")
print(f"Python三重循环: {time_loop:.4f}s")
print(f"NumPy @运算符: {time_vec:.6f}s")
print(f"加速比: {time_loop/time_vec:.1f}x")

# ============================================================
# 5. 实战：向量化计算多只股票的技术指标
# ============================================================

np.random.seed(42)
n_days = 500
n_stocks = 20
prices = np.cumprod(1 + np.random.randn(n_days, n_stocks) * 0.015, axis=0) * 100

# 向量化计算20日移动平均
def vectorized_ma(data, window):
    """使用cumsum技巧计算移动平均"""
    cumsum = np.cumsum(data, axis=0)
    result = np.full_like(data, np.nan)
    result[window-1:] = (cumsum[window-1:] -
                          np.vstack([np.zeros((1, data.shape[1])),
                                     cumsum[:-window]])) / window
    return result

# 向量化计算移动标准差
def vectorized_std(data, window):
    """使用cumsum技巧计算移动标准差"""
    ma = vectorized_ma(data, window)
    cumsum = np.cumsum(data**2, axis=0)
    cum_sq = np.full_like(data, np.nan)
    cum_sq[window-1:] = (cumsum[window-1:] -
                          np.vstack([np.zeros((1, data.shape[1])),
                                     cumsum[:-window]])) / window
    return np.sqrt(cum_sq - ma**2)

# 计算布林带
ma20 = vectorized_ma(prices, 20)
std20 = vectorized_std(prices, 20)
upper_band = ma20 + 2 * std20
lower_band = ma20 - 2 * std20

print(f"\n布林带计算完成:")
print(f"  MA20 shape: {ma20.shape}")
print(f"  上轨样本: {upper_band[30, 0]:.2f}")
print(f"  下轨样本: {lower_band[30, 0]:.2f}")

# 向量化RSI计算
def vectorized_rsi(prices, period=14):
    """向量化计算RSI"""
    delta = np.diff(prices, axis=0)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    # 使用指数移动平均
    avg_gain = np.zeros_like(prices)
    avg_loss = np.zeros_like(prices)
    avg_gain[period] = gain[:period].mean(axis=0)
    avg_loss[period] = loss[:period].mean(axis=0)

    for i in range(period, len(prices) - 1):
        avg_gain[i+1] = (avg_gain[i] * (period-1) + gain[i]) / period
        avg_loss[i+1] = (avg_loss[i] * (period-1) + loss[i]) / period

    rs = avg_gain / np.maximum(avg_loss, 1e-10)
    rsi = 100 - 100 / (1 + rs)
    rsi[:period] = np.nan
    return rsi

rsi = vectorized_rsi(prices)
print(f"\nRSI计算完成, shape: {rsi.shape}")
print(f"  RSI样本值: {rsi[30, 0]:.2f}")
```

### 1.1.4 线性代数运算

#### 概念讲解

线性代数是量化金融的数学基石。以下列出核心应用场景：

- **马科维茨投资组合理论**：协方差矩阵的特征值分解用于寻找有效前沿
- **主成分分析（PCA）**：降维、因子提取、风险分解
- **因子模型**：最小二乘法估计因子暴露
- **协方差矩阵正定化**：特征值清洗方法
- **风险平价模型**：矩阵求逆

**NumPy线性代数核心函数**：

| 函数 | 说明 | 金融应用 |
|------|------|---------|
| `np.dot()` / `@` | 矩阵乘法 | 组合收益计算 |
| `np.linalg.inv()` | 矩阵求逆 | 马科维茨优化 |
| `np.linalg.eig()` | 特征值分解 | PCA |
| `np.linalg.eigh()` | 对称矩阵特征值分解 | 协方差矩阵PCA |
| `np.linalg.svd()` | 奇异值分解 | 降维、矩阵近似 |
| `np.linalg.solve()` | 解线性方程组 | 拉格朗日乘数法 |
| `np.linalg.lstsq()` | 最小二乘 | 因子模型回归 |
| `np.linalg.det()` | 行列式 | 检查矩阵奇异性 |
| `np.linalg.norm()` | 范数 | 风险度量 |
| `np.linalg.cholesky()` | Cholesky分解 | 相关随机数生成 |
| `np.linalg.qr()` | QR分解 | 正交化 |
| `np.trace()` | 矩阵迹 | 组合方差简化计算 |

```python
import numpy as np

np.random.seed(42)

# ============================================================
# 1. 矩阵乘法与组合收益
# ============================================================

# 模拟252个交易日、10只资产的日收益率
daily_returns = np.random.randn(252, 10) * 0.02

# 投资组合权重（等权）
weights = np.ones(10) / 10

# 矩阵乘法计算组合日收益率
# R_portfolio = R_daily @ w
portfolio_returns = daily_returns @ weights
print("组合日收益率（前5天）:", np.round(portfolio_returns[:5], 4))
print("组合年化收益:", portfolio_returns.mean() * 252)
print("组合年化波动:", portfolio_returns.std() * np.sqrt(252))

# ============================================================
# 2. 协方差矩阵与相关系数矩阵
# ============================================================

# 协方差矩阵（年化）
cov_daily = np.cov(daily_returns, rowvar=False)
cov_annual = cov_daily * 252
print("\n年化协方差矩阵 shape:", cov_annual.shape)
print("对角线（各资产方差）:", np.round(np.diag(cov_annual), 4))

# 相关系数矩阵
corr_matrix = np.corrcoef(daily_returns, rowvar=False)
print("\n相关系数矩阵 shape:", corr_matrix.shape)
print("最大相关系数:", np.round(corr_matrix[np.triu_indices(10, 1)].max(), 4))

# ============================================================
# 3. 最小二乘法：因子模型回归
# ============================================================

# 模拟因子数据：3个因子，252天
n_obs = 252
n_factors = 3
factor_returns = np.random.randn(n_obs, n_factors) * 0.01
stock_returns = np.random.randn(n_obs) * 0.02

# 构建设计矩阵（加入截距项）
X = np.column_stack([np.ones(n_obs), factor_returns])
print("\n设计矩阵 X shape:", X.shape)  # (252, 4)

# 最小二乘法: beta = (X^T X)^{-1} X^T y
# 方法1：使用np.linalg.lstsq（推荐，数值稳定）
beta_lstsq, residuals, rank, sv = np.linalg.lstsq(X, stock_returns, rcond=None)
print("因子beta (lstsq):", np.round(beta_lstsq, 4))

# 方法2：手动公式
XtX = X.T @ X
Xty = X.T @ stock_returns
beta_manual = np.linalg.solve(XtX, Xty)
print("因子beta (手动):", np.round(beta_manual, 4))
print("两种方法一致:", np.allclose(beta_lstsq, beta_manual))

# R-squared
y_pred = X @ beta_lstsq
ss_res = np.sum((stock_returns - y_pred) ** 2)
ss_tot = np.sum((stock_returns - stock_returns.mean()) ** 2)
r_squared = 1 - ss_res / ss_tot
print(f"R-squared: {r_squared:.4f}")

# ============================================================
# 4. 特征值分解与PCA
# ============================================================

# 对协方差矩阵进行特征值分解
eigenvalues, eigenvectors = np.linalg.eigh(cov_annual)

# 按特征值从大到小排序
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

print("\n特征值（从大到小）:", np.round(eigenvalues, 6))
print("解释方差比例:", np.round(eigenvalues / eigenvalues.sum(), 4))
print("前3个主成分解释方差:", np.round(eigenvalues[:3].sum() / eigenvalues.sum(), 4))

# PCA降维：取前3个主成分
n_components = 3
principal_components = eigenvectors[:, :n_components]
print(f"\n主成分矩阵 shape: {principal_components.shape}")

# 将原始数据投影到主成分空间
# 标准化数据
standardized = (daily_returns - daily_returns.mean(axis=0)) / daily_returns.std(axis=0)
projected = standardized @ principal_components
print(f"投影后数据 shape: {projected.shape}")

# ============================================================
# 5. SVD（奇异值分解）
# ============================================================

# SVD: A = U @ S @ V^T
A = daily_returns
U, S, Vt = np.linalg.svd(A, full_matrices=False)
print(f"\nSVD结果:")
print(f"  U shape: {U.shape}")
print(f"  S shape: {S.shape}")
print(f"  Vt shape: {Vt.shape}")
print(f"  前5个奇异值: {np.round(S[:5], 4)}")

# 低秩近似（保留前k个奇异值）
k = 5
A_approx = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
print(f"\n低秩近似(k={k}):")
print(f"  原始矩阵Frobenius范数: {np.linalg.norm(A):.4f}")
print(f"  近似矩阵Frobenius范数: {np.linalg.norm(A_approx):.4f}")
print(f"  近似误差: {np.linalg.norm(A - A_approx):.4f}")
print(f"  信息保留比例: {np.sum(S[:k]**2) / np.sum(S**2):.4f}")

# ============================================================
# 6. Cholesky分解：生成相关随机数
# ============================================================

# 给定相关系数矩阵，生成相关正态随机数
target_corr = np.array([
    [1.0, 0.7, 0.3],
    [0.7, 1.0, 0.5],
    [0.3, 0.5, 1.0]
])

# Cholesky分解: C = L @ L^T
L = np.linalg.cholesky(target_corr)
print("\nCholesky下三角矩阵:\n", np.round(L, 4))

# 验证
print("L @ L^T 恢复原矩阵:", np.allclose(L @ L.T, target_corr))

# 生成相关随机数
n_samples = 10000
Z_independent = np.random.standard_normal((n_samples, 3))
Z_correlated = Z_independent @ L.T

# 验证相关系数
empirical_corr = np.corrcoef(Z_correlated.T)
print("\n目标相关系数矩阵:\n", np.round(target_corr, 3))
print("经验相关系数矩阵:\n", np.round(empirical_corr, 3))

# ============================================================
# 7. 马科维茨均值-方差优化
# ============================================================

def markowitz_min_variance(returns):
    """
    最小方差组合（无约束）
    w* = Sigma^{-1} @ 1 / (1^T @ Sigma^{-1} @ 1)
    """
    cov = np.cov(returns, rowvar=False) * 252
    cov_inv = np.linalg.inv(cov)
    ones = np.ones(returns.shape[1])
    w = cov_inv @ ones / (ones @ cov_inv @ ones)
    return w

def markowitz_target_return(returns, target):
    """
    给定目标收益的最优组合
    使用拉格朗日乘数法
    """
    cov = np.cov(returns, rowvar=False) * 252
    cov_inv = np.linalg.inv(cov)
    mu = returns.mean(axis=0) * 252
    ones = np.ones(returns.shape[1])

    A = ones @ cov_inv @ ones
    B = mu @ cov_inv @ ones
    C = mu @ cov_inv @ mu

    lam = (C - target * B) / (A * C - B * B)
    gamma = (target * A - B) / (A * C - B * B)
    w = lam * cov_inv @ ones + gamma * cov_inv @ mu
    return w

def portfolio_stats(weights, returns):
    """计算组合统计量"""
    mu = returns.mean(axis=0) * 252
    cov = np.cov(returns, rowvar=False) * 252
    port_ret = weights @ mu
    port_vol = np.sqrt(weights @ cov @ weights)
    return port_ret, port_vol

# 最小方差组合
w_minvar = markowitz_min_variance(daily_returns)
ret_mv, vol_mv = portfolio_stats(w_minvar, daily_returns)
print(f"\n最小方差组合:")
print(f"  权重: {np.round(w_minvar, 4)}")
print(f"  年化收益: {ret_mv:.4f}")
print(f"  年化波动: {vol_mv:.4f}")
print(f"  夏普比率: {(ret_mv - 0.03) / vol_mv:.4f}")

# 有效前沿
targets = np.linspace(ret_mv, 0.20, 20)
frontier_vols = []
for t in targets:
    try:
        w = markowitz_target_return(daily_returns, t)
        _, vol = portfolio_stats(w, daily_returns)
        frontier_vols.append(vol)
    except:
        frontier_vols.append(np.nan)

print(f"\n有效前沿: {len(frontier_vols)}个点")
print(f"  收益范围: [{targets[0]:.4f}, {targets[-1]:.4f}]")
print(f"  波动范围: [{min(frontier_vols):.4f}, {max(frontier_vols):.4f}]")

# ============================================================
# 8. 矩阵条件数与数值稳定性
# ============================================================

print("\n=== 数值稳定性检查 ===")
print(f"协方差矩阵条件数: {np.linalg.cond(cov_annual):.2f}")
print(f"协方差矩阵行列式: {np.linalg.det(cov_annual):.6e}")

# 近奇异矩阵的处理
near_singular = cov_annual.copy()
near_singular[0, 1] = near_singular[1, 0] = 0.999
print(f"\n近奇异矩阵条件数: {np.linalg.cond(near_singular):.2f}")

# 使用SVD进行正则化
U, S, Vt = np.linalg.svd(near_singular)
S_reg = np.maximum(S, 1e-6)  # 正则化
cov_reg = U @ np.diag(S_reg) @ Vt
print(f"正则化后条件数: {np.linalg.cond(cov_reg):.2f}")
```

### 1.1.5 随机数生成

#### 概念讲解

在量化金融中，随机数生成是蒙特卡洛模拟的基础。NumPy提供了丰富的随机数生成功能。

**NumPy随机数生成器演进**：
- 旧版API：`np.random.seed()`, `np.random.randn()` —— 全局状态，不推荐
- 新版API：`rng = np.random.default_rng()` —— 独立状态，推荐使用

**常用概率分布及其金融应用**：

| 分布 | 函数 | 金融应用 |
|------|------|---------|
| 均匀分布 | `rng.uniform()` | 蒙特卡洛积分、随机抽样 |
| 正态分布 | `rng.normal()` | 资产收益率、布朗运动 |
| 对数正态 | `rng.lognormal()` | 股票价格（GBM） |
| 指数分布 | `rng.exponential()` | 等待时间、违约时间 |
| 泊松分布 | `rng.poisson()` | 跳跃次数、事件计数 |
| Gamma分布 | `rng.gamma()` | 波动率建模 |
| Beta分布 | `rng.beta()` | 概率参数、权重 |
| t分布 | N/A（scipy） | 厚尾收益率 |
| 多元正态 | `rng.multivariate_normal()` | 相关资产联合模拟 |

```python
import numpy as np

# ============================================================
# 1. 新版随机数生成器API（推荐）
# ============================================================

# 创建独立的随机数生成器
rng = np.random.default_rng(seed=42)

# 均匀分布 U(0, 1)
uniform = rng.uniform(0, 1, 5)
print("均匀分布 U(0,1):", uniform)

# 标准正态分布 N(0, 1)
standard_normal = rng.standard_normal(5)
print("标准正态 N(0,1):", np.round(standard_normal, 4))

# 一般正态分布 N(mu, sigma)
normal = rng.normal(loc=100, scale=15, size=5)
print("正态 N(100,15):", np.round(normal, 4))

# 对数正态分布
lognormal = rng.lognormal(mean=0, sigma=0.3, size=5)
print("对数正态:", np.round(lognormal, 4))

# 指数分布
exponential = rng.exponential(scale=5, size=5)
print("指数分布:", np.round(exponential, 4))

# 泊松分布
poisson = rng.poisson(lam=2, size=5)
print("泊松分布:", poisson)

# Gamma分布
gamma = rng.gamma(shape=2, scale=2, size=5)
print("Gamma分布:", np.round(gamma, 4))

# Beta分布
beta = rng.beta(a=2, b=5, size=5)
print("Beta分布:", np.round(beta, 4))

# ============================================================
# 2. 多元正态分布与相关资产模拟
# ============================================================

# 定义均值向量和协方差矩阵
mu = np.array([0.0005, 0.0003, 0.0004])  # 日收益率均值
cov = np.array([
    [0.0004, 0.0002, 0.0001],
    [0.0002, 0.0003, 0.00015],
    [0.0001, 0.00015, 0.0005]
])

# 生成相关随机数
n_days = 252
correlated_returns = rng.multivariate_normal(mu, cov, size=n_days)
print(f"\n多元正态模拟 shape: {correlated_returns.shape}")
print("经验均值:", np.round(correlated_returns.mean(axis=0), 6))
print("目标均值:", mu)
print("经验协方差:\n", np.round(np.cov(correlated_returns.T), 6))
print("目标协方差:\n", cov)

# ============================================================
# 3. 蒙特卡洛模拟股票价格路径（GBM）
# ============================================================

def simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths, rng=None):
    """
    模拟几何布朗运动(GBM)股票价格路径

    参数:
        S0: 初始价格
        mu: 年化漂移率（预期收益率）
        sigma: 年化波动率
        T: 到期时间（年）
        n_steps: 时间步数
        n_paths: 模拟路径数
        rng: 随机数生成器

    返回:
        paths: (n_steps+1, n_paths) 价格矩阵

    GBM: dS = mu*S*dt + sigma*S*dW
    解析解: S(t) = S0 * exp((mu - 0.5*sigma^2)*t + sigma*W(t))
    """
    if rng is None:
        rng = np.random.default_rng()

    dt = T / n_steps
    # 生成标准正态随机数
    Z = rng.standard_normal((n_steps, n_paths))

    # 对数价格的增量
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z

    # 累积对数收益
    log_increments = drift + diffusion
    log_prices = np.concatenate([
        np.log(S0) * np.ones((1, n_paths)),
        np.log(S0) + np.cumsum(log_increments, axis=0)
    ])

    return np.exp(log_prices)

# 模拟参数
S0 = 100      # 初始价格
mu = 0.08      # 年化收益率8%
sigma = 0.25   # 年化波动率25%
T = 1.0        # 1年
n_steps = 252  # 252个交易日
n_paths = 1000 # 1000条路径

paths = simulate_gbm_paths(S0, mu, sigma, T, n_steps, n_paths)
print(f"\nGBM模拟结果:")
print(f"  路径数: {n_paths}, 时间步: {n_steps}")
print(f"  最终价格均值: {paths[-1].mean():.2f}")
print(f"  最终价格中位数: {np.median(paths[-1]):.2f}")
print(f"  最终价格标准差: {paths[-1].std():.2f}")
print(f"  理论期望: S0*exp(mu*T) = {S0 * np.exp(mu * T):.2f}")
print(f"  理论标准差: S0*exp(mu*T)*sqrt(exp(sigma^2*T)-1) = "
      f"{S0*np.exp(mu*T)*np.sqrt(np.exp(sigma**2*T)-1):.2f}")

# ============================================================
# 4. 蒙特卡洛估计欧式期权价格
# ============================================================

def mc_european_option(S0, K, T, r, sigma, option_type='call', n_paths=100000, rng=None):
    """
    蒙特卡洛方法定价欧式期权

    参数:
        S0: 标的资产当前价格
        K: 行权价格
        T: 到期时间（年）
        r: 无风险利率
        sigma: 波动率
        option_type: 'call' 或 'put'
        n_paths: 模拟路径数
    """
    if rng is None:
        rng = np.random.default_rng()

    # 在风险中性测度下模拟到期价格
    Z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    if option_type == 'call':
        payoff = np.maximum(ST - K, 0)
    else:
        payoff = np.maximum(K - ST, 0)

    price = np.exp(-r * T) * payoff.mean()
    std_error = np.exp(-r * T) * payoff.std() / np.sqrt(n_paths)
    return price, std_error

# 定价参数
S0, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.20

call_price, call_se = mc_european_option(S0, K, T, r, sigma, 'call')
put_price, put_se = mc_european_option(S0, K, T, r, sigma, 'put')

print(f"\n蒙特卡洛欧式期权定价 (n=100,000):")
print(f"  看涨期权: {call_price:.4f} +/- {call_se:.4f}")
print(f"  看跌期权: {put_price:.4f} +/- {put_se:.4f}")
print(f"  Put-Call Parity检验: {call_price - put_price - S0 + K*np.exp(-r*T):.6f} (应接近0)")

# ============================================================
# 5. 随机数质量检验
# ============================================================

from scipy import stats

# 正态性检验（Jarque-Bera）
Z = rng.standard_normal(10000)
jb_stat, jb_pval = stats.jarque_bera(Z)
print(f"\n随机数质量检验:")
print(f"  Jarque-Bera统计量: {jb_stat:.4f}, p值: {jb_pval:.4f}")
print(f"  正态性: {'通过' if jb_pval > 0.05 else '拒绝'}")

# 均匀性检验（Kolmogorov-Smirnov）
U = rng.uniform(0, 1, 10000)
ks_stat, ks_pval = stats.kstest(U, 'uniform')
print(f"  KS统计量: {ks_stat:.4f}, p值: {ks_pval:.4f}")
print(f"  均匀性: {'通过' if ks_pval > 0.05 else '拒绝'}")
```

### 1.1.6 练习题与参考答案

#### 练习题

**练习1.1**：创建形状为(252, 10)的数组模拟10只股票的对数日收益率（均值0.0003，标准差0.02），计算：
- (a) 每只股票的年化收益率和年化波动率
- (b) 所有股票的平均年化收益率
- (c) 收益率相关系数矩阵中绝对值最大的非对角线元素

**练习1.2**：给定 `a = np.array([1, 2, 3, 4, 5])` 和 `b = np.array([[10], [20], [30]])`，使用广播机制计算它们的外积，并解释广播过程。

**练习1.3**：使用cumsum向量化技巧，对形状为(1000, 50)的收益率矩阵计算20日移动平均和20日移动标准差。

**练习1.4**：对50只股票的日收益率矩阵（252天 x 50只股票），使用特征值分解进行PCA：
- (a) 计算前5个主成分的解释方差比例
- (b) 确定保留95%方差需要多少个主成分
- (c) 将原始数据投影到前5个主成分上

**练习1.5**：使用蒙特卡洛方法（10000条路径）估计欧式看涨期权价格。参数：S0=100, K=100, T=0.5, r=0.03, sigma=0.30。同时计算95%置信区间。

#### 参考答案

```python
import numpy as np
from scipy import stats

# ============================================================
# 练习1.1：股票收益率分析
# ============================================================
np.random.seed(42)
log_returns = np.random.normal(0.0003, 0.02, (252, 10))

# (a) 年化收益率和波动率
annual_returns = log_returns.mean(axis=0) * 252
annual_vols = log_returns.std(axis=0) * np.sqrt(252)
print("练习1.1 (a) 年化收益率:", np.round(annual_returns, 4))
print("年化波动率:", np.round(annual_vols, 4))

# (b) 平均年化收益率
print(f"\n(b) 平均年化收益率: {annual_returns.mean():.4f}")

# (c) 相关系数矩阵最大非对角线元素
corr = np.corrcoef(log_returns, rowvar=False)
# 将对角线设为0
np.fill_diagonal(corr, 0)
max_corr_idx = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
print(f"\n(c) 最大相关系数: {corr[max_corr_idx]:.4f}")
print(f"    位置: 股票{max_corr_idx[0]} vs 股票{max_corr_idx[1]}")

# ============================================================
# 练习1.2：广播外积
# ============================================================
a = np.array([1, 2, 3, 4, 5])     # shape: (5,)
b = np.array([[10], [20], [30]])   # shape: (3, 1)

# 广播过程:
# a的shape (5,) 补齐为 (1, 5)
# b的shape (3, 1) 保持
# (1, 5) 和 (3, 1) 都有维度为1，可以扩展
# a沿axis=0扩展为 (3, 5)
# b沿axis=1扩展为 (3, 5)
# 结果为 (3, 5) 的外积
result = a * b
print("\n练习1.2 外积结果:\n", result)
print("shape:", result.shape)

# ============================================================
# 练习1.3：向量化移动统计量
# ============================================================
np.random.seed(42)
returns = np.random.randn(1000, 50) * 0.02
window = 20

# 移动平均
cumsum = np.cumsum(returns, axis=0)
ma = np.full_like(returns, np.nan)
ma[window-1:] = (cumsum[window-1:] -
                  np.vstack([np.zeros((1, 50)), cumsum[:-window]])) / window

# 移动标准差
cumsum_sq = np.cumsum(returns**2, axis=0)
ma_sq = np.full_like(returns, np.nan)
ma_sq[window-1:] = (cumsum_sq[window-1:] -
                     np.vstack([np.zeros((1, 50)), cumsum_sq[:-window]])) / window
moving_std = np.sqrt(np.maximum(ma_sq - ma**2, 0))

print(f"\n练习1.3 移动平均 shape: {ma.shape}")
print(f"移动标准差 shape: {moving_std.shape}")
print(f"MA样本值: {ma[30, 0]:.6f}")
print(f"STD样本值: {moving_std[30, 0]:.6f}")

# ============================================================
# 练习1.4：PCA降维
# ============================================================
np.random.seed(42)
returns_50 = np.random.randn(252, 50) * 0.02
cov = np.cov(returns_50, rowvar=False) * 252

eigenvalues, eigenvectors = np.linalg.eigh(cov)
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# (a) 前5个主成分解释方差
explained_ratio = eigenvalues / eigenvalues.sum()
print(f"\n练习1.4 (a) 前5个主成分解释方差比例: {np.round(explained_ratio[:5], 4)}")
print(f"    累计: {np.round(explained_ratio[:5].sum(), 4)}")

# (b) 保留95%方差
cumulative = np.cumsum(explained_ratio)
n_components_95 = np.searchsorted(cumulative, 0.95) + 1
print(f"\n(b) 保留95%方差需要 {n_components_95} 个主成分")

# (c) 投影到前5个主成分
standardized = (returns_50 - returns_50.mean(axis=0)) / returns_50.std(axis=0)
projected = standardized @ eigenvectors[:, :5]
print(f"\n(c) 投影后 shape: {projected.shape}")

# ============================================================
# 练习1.5：蒙特卡洛期权定价
# ============================================================
rng = np.random.default_rng(seed=42)
S0, K, T, r, sigma = 100, 100, 0.5, 0.03, 0.30
n_paths = 10000

Z = rng.standard_normal(n_paths)
ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
payoffs = np.maximum(ST - K, 0)
price = np.exp(-r * T) * payoffs.mean()
std_error = np.exp(-r * T) * payoffs.std() / np.sqrt(n_paths)
ci_lower = price - 1.96 * std_error
ci_upper = price + 1.96 * std_error

print(f"\n练习1.5 蒙特卡洛看涨期权定价:")
print(f"  价格: {price:.4f}")
print(f"  标准误差: {std_error:.4f}")
print(f"  95%置信区间: [{ci_lower:.4f}, {ci_upper:.4f}]")
```

---

## 1.2 Pandas金融数据处理

### 1.2.1 Series与DataFrame核心操作

#### 概念讲解

Pandas是Python中最强大的数据分析库，专为处理表格数据和时间序列设计。在量化金融中，Pandas是数据清洗、特征工程和策略回测的核心工具。

**Pandas两大核心数据结构**：

| 结构 | 说明 | 金融应用 |
|------|------|---------|
| `Series` | 一维带标签数组 | 单只股票的时间序列 |
| `DataFrame` | 二维带标签表格 | 多只股票的面板数据 |

**DataFrame核心属性**：

| 属性 | 说明 |
|------|------|
| `df.index` | 行索引（通常是日期） |
| `df.columns` | 列名（股票代码等） |
| `df.dtypes` | 各列数据类型 |
| `df.shape` | 形状 (行数, 列数) |
| `df.values` | 底层NumPy数组 |
| `df.T` | 转置 |

```python
import pandas as pd
import numpy as np

# ============================================================
# 1. Series创建与操作
# ============================================================

# 从列表创建
s = pd.Series([100, 102, 98, 105, 103], name='price')
print('Series:\n', s)
print('索引:', s.index)
print('值:', s.values)
print('数据类型:', s.dtype)

# 指定自定义索引（日期）
dates = pd.date_range('2024-01-01', periods=5, freq='B')  # B=工作日
s = pd.Series([100, 102, 98, 105, 103], index=dates, name='AAPL')
print('\n带日期索引:\n', s)

# Series的向量化运算
print('\n收益率:', s.pct_change())
print('对数收益率:', np.log(s / s.shift(1)))
print('累计收益:', (1 + s.pct_change()).cumprod())

# Series统计
print('\n均值:', s.mean())
print('标准差:', s.std())
print('最大值:', s.max())
print('最小值:', s.min())
print('中位数:', s.median())
print('描述统计:', s.describe())

# ============================================================
# 2. DataFrame创建与操作
# ============================================================

# 从字典创建（模拟多只股票数据）
dates = pd.date_range('2024-01-01', periods=10, freq='B')
data = {
    'AAPL': [180, 182, 179, 183, 185, 184, 186, 188, 187, 190],
    'MSFT': [370, 372, 368, 375, 378, 376, 380, 382, 379, 385],
    'GOOGL': [140, 141, 139, 142, 144, 143, 145, 147, 146, 148],
    'AMZN': [150, 152, 149, 153, 155, 154, 156, 158, 157, 160],
    'TSLA': [240, 245, 238, 250, 255, 248, 260, 265, 258, 270]
}
df = pd.DataFrame(data, index=dates)
df.index.name = 'Date'
print('股票数据:\n', df)
print('\nShape:', df.shape)
print('列名:', df.columns.tolist())
print('数据类型:\n', df.dtypes)

# 列选择
print('\nAAPL列:', df['AAPL'].values)
print('多列选择:\n', df[['AAPL', 'MSFT']].head())

# 行选择（loc基于标签，iloc基于位置）
print('\nloc选择（日期切片）:\n', df.loc['2024-01-01':'2024-01-05', 'AAPL':'MSFT'])
print('\niloc选择（位置切片）:\n', df.iloc[0:3, 0:2])

# 布尔索引
print('\nAAPL>185的天数:', (df['AAPL'] > 185).sum())
print('筛选AAPL>185的行:\n', df[df['AAPL'] > 185])

# 组合条件
mask = (df['AAPL'] > 180) & (df['MSFT'] > 375)
print('\nAAPL>180且MSFT>375:\n', df[mask])

# ============================================================
# 3. 列运算与新增列
# ============================================================

# 计算日收益率
returns = df.pct_change()
print('\n日收益率:\n', returns.round(4))

# 计算对数收益率
log_returns = np.log(df / df.shift(1))
print('\n对数收益率:\n', log_returns.round(4))

# 新增列：组合收益
weights = {'AAPL': 0.3, 'MSFT': 0.25, 'GOOGL': 0.2, 'AMZN': 0.15, 'TSLA': 0.1}
returns['Portfolio'] = returns[list(weights.keys())].dot(pd.Series(weights))
print('\n含组合收益:\n', returns.round(4))

# 新增列：移动平均
df['AAPL_MA5'] = df['AAPL'].rolling(5).mean()
print('\n含移动平均:\n', df.round(2))

# ============================================================
# 4. 排序与排名
# ============================================================

# 按值排序
print('\nAAPL最高价前3天:', df.nlargest(3, 'AAPL')[['AAPL']])
print('AAPL最低价前3天:', df.nsmallest(3, 'AAPL')[['AAPL']])

# 按索引排序
df_unsorted = df.sample(frac=1, random_state=42)  # 随机打乱
df_sorted = df_unsorted.sort_index()
print('\n排序后索引:', df_sorted.index[:3].tolist())

# 排名
print('\n各股票最后一天价格排名:', df.iloc[-1].rank(ascending=False))
```

### 1.2.2 时间序列处理

#### 概念讲解

金融数据本质上都是时间序列。Pandas提供了强大的时间序列处理功能，是量化分析的核心工具。

**核心时间序列操作**：

| 函数 | 说明 | 金融应用 |
|------|------|---------|
| `pct_change()` | 百分比变化 | 日收益率 |
| `shift(n)` | 平移n期 | 滞后收益、动量因子 |
| `diff(n)` | n阶差分 | 收益率计算 |
| `rolling(w)` | 滚动窗口 | 移动平均、移动标准差 |
| `ewm(span)` | 指数加权移动 | EMA、EWMA波动率 |
| `resample(freq)` | 重采样 | 周收益、月收益 |
| `cumsum()` / `cumprod()` | 累积和/积 | 累积收益曲线 |
| `expanding()` | 扩展窗口 | 历史最大回撤 |

```python
import pandas as pd
import numpy as np

# ============================================================
# 1. 生成模拟金融时间序列
# ============================================================

np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=252, freq='B')
n_stocks = 5
stock_names = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']

# 模拟价格路径
returns = np.random.normal(0.0005, 0.02, (252, n_stocks))
prices = pd.DataFrame(
    100 * np.exp(np.cumsum(returns, axis=0)),
    index=dates,
    columns=stock_names
)
print('价格数据 shape:', prices.shape)
print('前5天:\n', prices.head())
print('后5天:\n', prices.tail())

# ============================================================
# 2. pct_change：计算收益率
# ============================================================

daily_returns = prices.pct_change().dropna()
print('\n日收益率描述统计:\n', daily_returns.describe().round(4))

# 多期收益率
weekly_returns = prices.pct_change(5).dropna()  # 5日收益率
monthly_returns = prices.pct_change(21).dropna()  # ~21日收益率
print('\n5日收益率均值:\n', weekly_returns.mean().round(4))
print('\n21日收益率均值:\n', monthly_returns.mean().round(4))

# ============================================================
# 3. shift：时间平移（滞后/超前）
# ============================================================

# 滞后1期收益（前一天的收益率）
daily_returns['AAPL_Lag1'] = daily_returns['AAPL'].shift(1)
print('\n含滞后收益:\n', daily_returns[['AAPL', 'AAPL_Lag1']].head())

# 自相关系数
autocorr_1 = daily_returns['AAPL'].autocorr(lag=1)
autocorr_5 = daily_returns['AAPL'].autocorr(lag=5)
print(f'\nAAPL 1阶自相关: {autocorr_1:.4f}')
print(f'AAPL 5阶自相关: {autocorr_5:.4f}')

# 动量因子：过去N日累计收益
for period in [5, 10, 20]:
    daily_returns[f'Momentum_{period}d'] = (
        np.log(prices / prices.shift(period))
    )
print('\n动量因子:\n', daily_returns[[f'Momentum_{p}d' for p in [5,10,20]]].dropna().head())

# ============================================================
# 4. rolling：滚动窗口统计
# ============================================================

# 移动平均
ma_5 = prices['AAPL'].rolling(5).mean()
ma_20 = prices['AAPL'].rolling(20).mean()
ma_60 = prices['AAPL'].rolling(60).mean()

# 移动标准差（波动率）
vol_20 = daily_returns['AAPL'].rolling(20).std() * np.sqrt(252)
print('\n20日年化波动率（最后5天）:\n', vol_20.tail().round(4))

# 移动相关系数
rolling_corr = daily_returns['AAPL'].rolling(60).corr(daily_returns['MSFT'])
print('\n60日滚动相关系数（最后5天）:\n', rolling_corr.tail().round(4))

# 移动偏度和峰度
rolling_skew = daily_returns['AAPL'].rolling(60).skew()
rolling_kurt = daily_returns['AAPL'].rolling(60).kurt()
print('\n60日滚动偏度:', rolling_skew.tail().round(4).values)
print('60日滚动峰度:', rolling_kurt.tail().round(4).values)

# ============================================================
# 5. ewm：指数加权移动
# ============================================================

# EMA（指数移动平均）
ema_12 = prices['AAPL'].ewm(span=12).mean()
ema_26 = prices['AAPL'].ewm(span=26).mean()

# MACD
macd = ema_12 - ema_26
signal = macd.ewm(span=9).mean()
histogram = macd - signal
print('\nMACD（最后5天）:', macd.tail().round(4).values)
print('Signal:', signal.tail().round(4).values)
print('Histogram:', histogram.tail().round(4).values)

# EWMA波动率（RiskMetrics模型）
lambda_ = 0.94  # RiskMetrics参数
ewma_vol = daily_returns['AAPL'].ewm(alpha=1-lambda_).std() * np.sqrt(252)
print('\nEWMA年化波动率（最后5天）:', ewma_vol.tail().round(4).values)

# ============================================================
# 6. resample：重采样
# ============================================================

# 周重采样（取每周最后一个交易日的收盘价）
weekly_prices = prices.resample('W').last()
print('\n周重采样 shape:', weekly_prices.shape)
print(weekly_prices.head())

# 周收益率
weekly_returns = prices.resample('W').apply(lambda x: (x.iloc[-1] / x.iloc[0] - 1))
print('\n周收益率:\n', weekly_returns.head().round(4))

# 月度统计
monthly_stats = prices.resample('M').agg(['first', 'last', 'mean', 'std'])
print('\n月度统计:\n', monthly_stats.round(2))

# 季度收益率
quarterly_returns = prices.resample('Q').last().pct_change().dropna()
print('\n季度收益率:\n', quarterly_returns.round(4))

# ============================================================
# 7. expanding：扩展窗口（累积统计）
# ============================================================

# 累积收益率
cum_returns = (1 + daily_returns).cumprod()
print('\n累积收益率（最后一天）:\n', cum_returns.iloc[-1].round(4))

# 历史最大回撤
cum_max = cum_returns.cummax()
drawdown = (cum_returns - cum_max) / cum_max
max_drawdown = drawdown.min()
max_dd_date = drawdown.idxmin()
print(f'\n最大回撤: {max_drawdown:.4f}')
print(f'最大回撤日期: {max_dd_date}')

# 扩展窗口移动平均（从第一天开始的均值）
expanding_mean = prices['AAPL'].expanding().mean()
print('\n扩展窗口均值（前5天）:', expanding_mean.head().round(2).values)
```

### 1.2.3 金融数据清洗与处理

#### 概念讲解

真实金融数据通常存在各种质量问题：缺失值、异常值、重复数据等。数据清洗是量化分析的第一步。

```python
import pandas as pd
import numpy as np

# ============================================================
# 1. 模拟含问题的金融数据
# ============================================================

np.random.seed(42)
dates = pd.date_range('2024-01-01', periods=30, freq='B')
data = {
    'AAPL': [180 + i*0.5 + np.random.randn()*2 for i in range(30)],
    'MSFT': [370 + i*0.3 + np.random.randn()*3 for i in range(30)],
    'GOOGL': [140 + i*0.2 + np.random.randn()*1.5 for i in range(30)]
}
df = pd.DataFrame(data, index=dates)

# 人为引入问题
df.loc[dates[5], 'AAPL'] = np.nan       # 缺失值
df.loc[dates[10], 'MSFT'] = np.nan      # 缺失值
df.loc[dates[15], 'GOOGL'] = 9999       # 异常值
df.loc[dates[3], 'AAPL'] = 0            # 异常值（价格不可能为0）
df.loc[dates[20], 'AAPL'] = df.loc[dates[19], 'AAPL']  # 重复值

print('含问题的数据:\n', df.round(2))

# ============================================================
# 2. 缺失值检测与处理
# ============================================================

print('\n缺失值统计:')
print(df.isnull().sum())
print('\n缺失值比例:')
print((df.isnull().sum() / len(df) * 100).round(2))

# 方法1：前向填充（金融数据最常用）
df_ffill = df.fillna(method='ffill')
print('\n前向填充后:', df_ffill.isnull().sum().sum(), '个缺失值')

# 方法2：后向填充
df_bfill = df.fillna(method='bfill')

# 方法3：插值
df_interp = df.interpolate(method='linear')

# 方法4：删除含缺失值的行
df_drop = df.dropna()
print('删除后shape:', df_drop.shape)

# ============================================================
# 3. 异常值检测与处理
# ============================================================

# Z-score方法
from scipy import stats
z_scores = np.abs(stats.zscore(df, nan_policy='omit'))
outliers_z = np.where(z_scores > 3)
print('\nZ-score异常值位置:', list(zip(outliers_z[0], outliers_z[1])))

# IQR方法
Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1
outliers_iqr = ((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR)))
print('\nIQR异常值数量:\n', outliers_iqr.sum())

# 处理异常值：用前后均值替换
df_clean = df.copy()
for col in df_clean.columns:
    median_val = df_clean[col].median()
    std_val = df_clean[col].std()
    mask = (df_clean[col] > median_val + 5*std_val) | (df_clean[col] < median_val - 5*std_val)
    df_clean.loc[mask, col] = np.nan
df_clean = df_clean.fillna(method='ffill')
print('\n清洗后数据:\n', df_clean.round(2))

# ============================================================
# 4. 重复数据处理
# ============================================================

print('\n重复行数:', df.duplicated().sum())
df_no_dup = df.drop_duplicates()
print('去重后shape:', df_no_dup.shape)

# ============================================================
# 5. 数据类型转换
# ============================================================

# 字符串转日期
date_str = pd.Series(['2024-01-15', '2024-02-20', '2024-03-25'])
dates_parsed = pd.to_datetime(date_str)
print('\n解析日期:', dates_parsed)

# 字符串转数值
price_str = pd.Series(['100.50', '102.30', '98.70'])
price_num = pd.to_numeric(price_str)
print('解析数值:', price_num.values)

# ============================================================
# 6. 完整数据清洗流程
# ============================================================

def clean_financial_data(df):
    """金融数据清洗流程"""
    df = df.copy()
    
    # 1. 处理缺失值（前向填充 + 后向填充）
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    # 2. 检测并处理异常值（MAD方法）
    for col in df.columns:
        median = df[col].median()
        mad = np.abs(df[col] - median).median() * 1.4826  # MAD缩放
        if mad > 0:
            lower = median - 5 * mad
            upper = median + 5 * mad
            mask = (df[col] < lower) | (df[col] > upper)
            df.loc[mask, col] = np.nan
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    # 3. 去除零值和负值（价格不能<=0）
    df = df.replace(0, np.nan).fillna(method='ffill')
    df = df[df > 0].dropna()
    
    # 4. 去除重复行
    df = df[~df.index.duplicated(keep='first')]
    
    return df

df_cleaned = clean_financial_data(df)
print('\n清洗后数据 shape:', df_cleaned.shape)
print('缺失值:', df_cleaned.isnull().sum().sum())
```

### 1.2.4 多表合并（merge、join、concat）

#### 概念讲解

在量化分析中，经常需要合并来自不同来源的数据：价格数据、基本面数据、因子数据等。Pandas提供了三种主要的合并方式。

| 方法 | 说明 | 适用场景 |
|------|------|---------|
| `pd.merge()` | 基于列的数据库式合并 | 合并不同数据源的相同股票数据 |
| `df.join()` | 基于索引的合并 | 合并相同索引（日期）的数据 |
| `pd.concat()` | 沿轴堆叠 | 拼接多个时间序列 |

```python
import pandas as pd
import numpy as np

# ============================================================
# 1. 模拟多源数据
# ============================================================

dates = pd.date_range('2024-01-01', periods=10, freq='B')

# 价格数据
prices = pd.DataFrame({
    'AAPL': [180, 182, 179, 183, 185, 184, 186, 188, 187, 190],
    'MSFT': [370, 372, 368, 375, 378, 376, 380, 382, 379, 385]
}, index=dates)

# 成交量数据
volume = pd.DataFrame({
    'AAPL': [50e6, 55e6, 48e6, 60e6, 52e6, 45e6, 58e6, 62e6, 53e6, 65e6],
    'MSFT': [30e6, 32e6, 28e6, 35e6, 33e6, 31e6, 36e6, 38e6, 34e6, 40e6]
}, index=dates)

# 基本面数据（不同日期）
fundamentals = pd.DataFrame({
    'Ticker': ['AAPL', 'MSFT', 'GOOGL'],
    'PE_Ratio': [28.5, 32.1, 25.3],
    'MarketCap_B': [2800, 2750, 1750],
    'DividendYield': [0.005, 0.007, 0.0]
})

# 因子数据（不同频率）
factor_dates = pd.date_range('2024-01-01', periods=5, freq='W')
factors = pd.DataFrame({
    'Momentum': [0.02, 0.03, 0.01, -0.01, 0.02],
    'Value': [0.01, -0.02, 0.03, 0.01, -0.01],
    'Quality': [0.015, 0.02, 0.01, 0.025, 0.015]
}, index=factor_dates)

# ============================================================
# 2. pd.merge：基于列的合并
# ============================================================

# 将基本面数据合并到价格数据
prices_melted = prices.reset_index().melt(
    id_vars='index', var_name='Ticker', value_name='Price'
)
merged = pd.merge(prices_melted, fundamentals, on='Ticker')
print('merge结果:\n', merged.head(10))

# 不同类型的merge
# inner: 只保留匹配的行（默认）
# outer: 保留所有行
# left: 保留左表所有行
# right: 保留右表所有行
print('\nmerge类型示例:')
print('inner:', pd.merge(
    pd.DataFrame({'A': [1,2,3]}),
    pd.DataFrame({'A': [2,3,4], 'B': ['a','b','c']}),
    on='A', how='inner')
)

# ============================================================
# 3. df.join：基于索引的合并
# ============================================================

# 价格和成交量有相同索引，直接join
price_vol = prices.join(volume, lsuffix='_price', rsuffix='_vol')
print('\njoin结果:\n', price_vol.head())

# 计算换手率
for col in prices.columns:
    price_vol[f'{col}_Turnover'] = (
        price_vol[f'{col}_vol'] / price_vol[f'{col}_price']
    )
print('\n换手率:\n', price_vol[[c for c in price_vol.columns if 'Turnover' in c]].head())

# ============================================================
# 4. pd.concat：沿轴堆叠
# ============================================================

# 纵向拼接（增加行）
prices_q1 = prices.iloc[:5]
prices_q2 = prices.iloc[5:]
prices_full = pd.concat([prices_q1, prices_q2])
print('\n纵向拼接 shape:', prices_full.shape)

# 横向拼接（增加列）
returns = prices.pct_change().dropna()
combined = pd.concat([prices, returns], axis=1, keys=['Price', 'Return'])
print('\n横向拼接 shape:', combined.shape)
print('列层级:', combined.columns[:4].tolist())

# ============================================================
# 5. 实战：合并多源数据构建因子面板
# ============================================================

# 构建完整的分析面板
panel = prices.copy()
panel['AAPL_Return'] = prices['AAPL'].pct_change()
panel['AAPL_MA5'] = prices['AAPL'].rolling(5).mean()
panel['AAPL_Vol20'] = prices['AAPL'].pct_change().rolling(20).std() * np.sqrt(252)

# 添加基本面数据（广播）
for ticker in ['AAPL', 'MSFT']:
    pe = fundamentals.loc[fundamentals['Ticker']==ticker, 'PE_Ratio'].values[0]
    panel[f'{ticker}_PE'] = pe

print('\n因子面板:\n', panel.round(4).dropna().head())
```

### 1.2.5 GroupBy聚合操作

#### 概念讲解

GroupBy是数据分析中最强大的操作之一，遵循"拆分-应用-合并"（Split-Apply-Combine）范式。

```python
import pandas as pd
import numpy as np

# ============================================================
# 1. 创建分组数据
# ============================================================

np.random.seed(42)
n_days = 252
dates = pd.date_range('2023-01-01', periods=n_days, freq='B')

# 生成多只股票数据，含行业分类
stocks_data = []
sectors = {'AAPL': 'Tech', 'MSFT': 'Tech', 'JPM': 'Finance', 'GS': 'Finance',
           'JNJ': 'Healthcare', 'PFE': 'Healthcare'}

for ticker, sector in sectors.items():
    mu = 0.0005 if sector == 'Tech' else 0.0003
    sigma = 0.02 if sector == 'Tech' else 0.015
    ret = np.random.normal(mu, sigma, n_days)
    price = 100 * np.exp(np.cumsum(ret))
    for i in range(n_days):
        stocks_data.append({
            'Date': dates[i], 'Ticker': ticker, 'Sector': sector,
            'Price': price[i], 'Return': ret[i]
        })

df = pd.DataFrame(stocks_data)
print('数据 shape:', df.shape)
print('列:', df.columns.tolist())
print('\n前10行:\n', df.head(10))

# ============================================================
# 2. 基本GroupBy操作
# ============================================================

# 按股票分组统计
ticker_stats = df.groupby('Ticker')['Return'].agg(
    ['mean', 'std', 'skew', 'count']
)
print('\n按股票统计:\n', ticker_stats.round(6))

# 按行业分组统计
sector_stats = df.groupby('Sector')['Return'].agg(
    ['mean', 'std', 'min', 'max']
)
print('\n按行业统计:\n', sector_stats.round(6))

# ============================================================
# 3. 多种聚合函数
# ============================================================

# 自定义聚合
def sharpe_ratio(returns):
    return (returns.mean() * 252) / (returns.std() * np.sqrt(252))

agg_results = df.groupby('Ticker')['Return'].agg(
    Annual_Return=lambda x: x.mean() * 252,
    Annual_Vol=lambda x: x.std() * np.sqrt(252),
    Sharpe=sharpe_ratio,
    Max_Drawdown=lambda x: (x.cumsum().cummax() - x.cumsum()).max()
)
print('\n多指标聚合:\n', agg_results.round(4))

# ============================================================
# 4. 分组变换（transform）
# ============================================================

# 行业内标准化（z-score）
df['Return_ZScore'] = df.groupby('Sector')['Return'].transform(
    lambda x: (x - x.mean()) / x.std()
)
print('\n行业内标准化（前10行）:\n', df[['Ticker', 'Sector', 'Return', 'Return_ZScore']].head(10).round(4))

# 行业内排名
df['Sector_Rank'] = df.groupby(['Date', 'Sector'])['Return'].rank(pct=True)
print('\n行业内排名（样本）:\n', df[df['Date']==dates[0]][['Ticker', 'Sector', 'Return', 'Sector_Rank']])

# ============================================================
# 5. 分组过滤（filter）
# ============================================================

# 筛选年化波动率小于20%的股票
low_vol = df.groupby('Ticker').filter(
    lambda x: x['Return'].std() * np.sqrt(252) < 0.20
)
print('\n低波动股票:', low_vol['Ticker'].unique())

# ============================================================
# 6. 分组应用（apply）
# ============================================================

# 按股票计算最大回撤
def max_drawdown(group):
    cum_ret = (1 + group['Return']).cumprod()
    cum_max = cum_ret.cummax()
    dd = (cum_ret - cum_max) / cum_max
    return dd.min()

mdd_by_ticker = df.groupby('Ticker').apply(max_drawdown)
print('\n各股票最大回撤:\n', mdd_by_ticker.round(4))

# 按行业计算相关系数矩阵
def corr_matrix(group):
    pivot = group.pivot(index='Date', columns='Ticker', values='Return')
    return pivot.corr()

tech_corr = df[df['Sector']=='Tech'].groupby('Sector').apply(corr_matrix)
print('\nTech行业相关系数矩阵:\n', tech_corr.iloc[0].round(4))
```

### 1.2.6 练习题与参考答案

#### 练习题

**练习1.6**：创建一个包含5只股票、252个交易日的DataFrame，计算每只股票的：
- (a) 日收益率、5日动量、20日波动率
- (b) 滚动60日夏普比率
- (c) 最大回撤及发生日期

**练习1.7**：给定两个DataFrame——价格数据和基本面数据（PE、PB、ROE），使用merge将它们合并，并计算PE倒数（EP比率）作为价值因子。

**练习1.8**：对10只股票的日收益率数据，按行业分组计算：
- (a) 各行业的平均年化收益和波动率
- (b) 行业内收益率的截面排名
- (c) 各行业内收益率最高的股票

#### 参考答案

```python
import pandas as pd
import numpy as np

# ============================================================
# 练习1.6
# ============================================================
np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=252, freq='B')
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
returns = np.random.normal(0.0005, 0.02, (252, 5))
prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)),
                     index=dates, columns=tickers)
daily_ret = prices.pct_change().dropna()

# (a) 日收益率、5日动量、20日波动率
momentum_5d = np.log(prices / prices.shift(5))
vol_20d = daily_ret.rolling(20).std() * np.sqrt(252)
print('练习1.6 (a):')
print('日收益率shape:', daily_ret.shape)
print('5日动量shape:', momentum_5d.shape)
print('20日波动率:\n', vol_20d.tail().round(4))

# (b) 滚动60日夏普比率
rolling_sharpe = (daily_ret.rolling(60).mean() * 252) / (daily_ret.rolling(60).std() * np.sqrt(252))
print('\n(b) 60日夏普比率:\n', rolling_sharpe.tail().round(4))

# (c) 最大回撤
cum_ret = (1 + daily_ret).cumprod()
cum_max = cum_ret.cummax()
drawdown = (cum_ret - cum_max) / cum_max
for ticker in tickers:
    mdd = drawdown[ticker].min()
    mdd_date = drawdown[ticker].idxmin()
    print(f'\n(c) {ticker}: 最大回撤={mdd:.4f}, 日期={mdd_date.date()}')

# ============================================================
# 练习1.7
# ============================================================
fundamentals = pd.DataFrame({
    'Ticker': tickers,
    'PE': [28.5, 32.1, 25.3, 58.2, 75.0],
    'PB': [45.0, 12.5, 6.2, 8.5, 15.0],
    'ROE': [0.25, 0.30, 0.22, 0.15, 0.18]
})

# 获取最新价格
latest_prices = prices.iloc[-1].reset_index()
latest_prices.columns = ['Date', 'Price']
latest_prices['Ticker'] = tickers
merged = pd.merge(latest_prices[['Ticker', 'Price']], fundamentals, on='Ticker')
merged['EP'] = 1 / merged['PE']  # EP比率
print('\n练习1.7 合并结果:\n', merged.round(4))

# ============================================================
# 练习1.8
# ============================================================
np.random.seed(42)
sectors = {'AAPL':'Tech','MSFT':'Tech','GOOGL':'Tech',
           'JPM':'Finance','GS':'Finance','BAC':'Finance',
           'JNJ':'Health','PFE':'Health','UNH':'Health','MRK':'Health'}
all_data = []
for ticker, sector in sectors.items():
    ret = np.random.normal(0.0004, 0.018, 252)
    for i, date in enumerate(dates):
        all_data.append({'Date':date,'Ticker':ticker,'Sector':sector,'Return':ret[i]})
df = pd.DataFrame(all_data)

# (a) 行业统计
sector_stats = df.groupby('Sector')['Return'].agg(
    Ann_Return=lambda x: x.mean()*252,
    Ann_Vol=lambda x: x.std()*np.sqrt(252)
)
print('\n练习1.8 (a) 行业统计:\n', sector_stats.round(4))

# (b) 截面排名
df['Sector_Rank'] = df.groupby(['Date','Sector'])['Return'].rank(ascending=False)
print('\n(b) 排名样本:', df[df['Date']==dates[0]][['Ticker','Sector','Return','Sector_Rank']].values)

# (c) 行业最高收益股票
top_by_sector = df.loc[df.groupby(['Date','Sector'])['Return'].idxmax()]
print('\n(c) 各行业最高收益股票（第一天）:', top_by_sector[top_by_sector['Date']==dates[0]][['Ticker','Sector','Return']].values)
```

---

## 1.3 金融数据可视化

### 1.3.1 Matplotlib基础绘图

#### 概念讲解

Matplotlib是Python最基础的绘图库，几乎所有高级可视化库（如Seaborn、Plotly）都基于它。在量化金融中，数据可视化是策略分析和报告输出的核心环节。

**Matplotlib核心架构**：
- `Figure`：画布（最外层容器）
- `Axes`：坐标轴（绘图区域）
- `Artist`：所有可见元素（线条、文字、图例等）

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False  # 负号显示
plt.rcParams['figure.figsize'] = (12, 6)    # 默认图大小
plt.rcParams['figure.dpi'] = 100              # 分辨率
plt.rcParams['grid.alpha'] = 0.3              # 网格透明度

# ============================================================
# 1. 模拟数据
# ============================================================

np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=252, freq='B')
n_stocks = 5
stock_names = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
returns = np.random.normal(0.0005, 0.02, (252, n_stocks))
prices = pd.DataFrame(
    100 * np.exp(np.cumsum(returns, axis=0)),
    index=dates, columns=stock_names
)

# ============================================================
# 2. 基础折线图：价格走势
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))
for col in prices.columns:
    ax.plot(prices.index, prices[col], label=col, linewidth=1.5)
ax.set_title('Stock Price Trends (2023)', fontsize=16)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price ($)', fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('price_trends.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 3. 收益率分布直方图
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 日收益率直方图
daily_ret = prices.pct_change().dropna()
axes[0].hist(daily_ret['AAPL'], bins=50, density=True, alpha=0.7, color='steelblue')
axes[0].axvline(daily_ret['AAPL'].mean(), color='red', linestyle='--', label='Mean')
axes[0].set_title('AAPL Daily Return Distribution', fontsize=14)
axes[0].set_xlabel('Return', fontsize=12)
axes[0].set_ylabel('Density', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Q-Q图（正态性检验）
from scipy import stats
stats.probplot(daily_ret['AAPL'].values, dist='norm', plot=axes[1])
axes[1].set_title('Q-Q Plot (Normal)', fontsize=14)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('return_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 4. 相关性热力图
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))
corr = daily_ret.corr()
im = ax.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, fontsize=10)
ax.set_yticklabels(corr.columns, fontsize=10)

# 在每个格子中标注数值
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=10)
plt.colorbar(im, ax=ax, label='Correlation')
ax.set_title('Correlation Heatmap', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 1.3.2 K线图绘制

#### 概念讲解

K线图（蜡烛图）是金融分析中最经典的图表，展示开盘价、最高价、最低价和收盘价（OHLC）。

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 生成OHLC数据
# ============================================================

np.random.seed(42)
n_days = 60
dates = pd.date_range('2024-01-01', periods=n_days, freq='B')

# 模拟价格路径
close = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, n_days)))
high = close * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
low = close * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
open_price = close * (1 + np.random.normal(0, 0.005, n_days))

ohlc = pd.DataFrame({
    'Open': open_price, 'High': high, 'Low': low, 'Close': close
}, index=dates)

# ============================================================
# 2. K线图绘制函数
# ============================================================

def plot_candlestick(ax, ohlc, width=0.6, colorup='red', colordown='green'):
    """
    绘制K线图
    
    参数:
        ax: matplotlib Axes对象
        ohlc: DataFrame with columns [Open, High, Low, Close]
        width: 蜡烛宽度
        colorup: 阳线颜色（涨）
        colordown: 阴线颜色（跌）
    """
    for i in range(len(ohlc)):
        row = ohlc.iloc[i]
        date_num = i  # 用数字索引作为x轴
        
        # 判断涨跌
        if row['Close'] >= row['Open']:
            color = colorup
            body_bottom = row['Open']
            body_height = row['Close'] - row['Open']
        else:
            color = colordown
            body_bottom = row['Close']
            body_height = row['Open'] - row['Close']
        
        # 绘制影线（上下影线）
        ax.plot([date_num, date_num], [row['Low'], row['High']],
                color=color, linewidth=0.8)
        
        # 绘制实体
        rect = Rectangle(
            (date_num - width/2, body_bottom), width, body_height,
            facecolor=color, edgecolor=color
        )
        ax.add_patch(rect)
    
    # 设置x轴为日期
    tick_positions = range(0, len(ohlc), 5)
    tick_labels = [ohlc.index[i].strftime('%m-%d') for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45)

# 绘制K线图
fig, ax = plt.subplots(figsize=(16, 8))
plot_candlestick(ax, ohlc)
ax.set_title('Candlestick Chart', fontsize=16)
ax.set_ylabel('Price ($)', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('candlestick.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 1.3.3 技术指标可视化

#### 概念讲解

技术指标可视化是量化分析的重要组成部分。本节将绘制布林带、RSI、MACD等经典技术指标。

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 模拟数据
np.random.seed(42)
n_days = 200
dates = pd.date_range('2023-06-01', periods=n_days, freq='B')
close = pd.Series(
    100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.02, n_days))),
    index=dates, name='Close'
)

# ============================================================
# 1. 布林带（Bollinger Bands）
# ============================================================

ma20 = close.rolling(20).mean()
std20 = close.rolling(20).std()
upper = ma20 + 2 * std20
lower = ma20 - 2 * std20

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(close.index, close, label='Price', color='black', linewidth=1)
ax.plot(ma20.index, ma20, label='MA20', color='blue', linewidth=1.5)
ax.fill_between(upper.index, lower, upper, alpha=0.1, color='gray', label='Bollinger Band')
ax.plot(upper.index, upper, color='gray', linestyle='--', linewidth=0.8)
ax.plot(lower.index, lower, color='gray', linestyle='--', linewidth=0.8)
ax.set_title('Bollinger Bands', fontsize=16)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('bollinger_bands.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 2. RSI（相对强弱指标）
# ============================================================

delta = close.diff()
gain = delta.where(delta > 0, 0)
loss = (-delta).where(delta < 0, 0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
rsi = 100 - 100 / (1 + rs)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[2, 1], sharex=True)
ax1.plot(close.index, close, label='Price', color='black')
ax1.set_title('Price & RSI', fontsize=16)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

ax2.plot(rsi.index, rsi, label='RSI(14)', color='purple', linewidth=1.5)
ax2.axhline(70, color='red', linestyle='--', alpha=0.5, label='Overbought (70)')
ax2.axhline(30, color='green', linestyle='--', alpha=0.5, label='Oversold (30)')
ax2.fill_between(rsi.index, 30, 70, alpha=0.1, color='gray')
ax2.set_ylabel('RSI', fontsize=12)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rsi.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 3. MACD（移动平均收敛/发散）
# ============================================================

ema12 = close.ewm(span=12).mean()
ema26 = close.ewm(span=26).mean()
macd_line = ema12 - ema26
signal_line = macd_line.ewm(span=9).mean()
histogram = macd_line - signal_line

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[2, 1], sharex=True)
ax1.plot(close.index, close, label='Price', color='black')
ax1.plot(ema12.index, ema12, label='EMA12', color='blue', linewidth=1)
ax1.plot(ema26.index, ema26, label='EMA26', color='red', linewidth=1)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

ax2.plot(macd_line.index, macd_line, label='MACD', color='blue', linewidth=1.5)
ax2.plot(signal_line.index, signal_line, label='Signal', color='red', linewidth=1.5)
colors = ['red' if h > 0 else 'green' for h in histogram]
ax2.bar(histogram.index, histogram, color=colors, alpha=0.6, width=0.8)
ax2.axhline(0, color='black', linewidth=0.5)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('macd.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 1.3.4 多子图布局

#### 概念讲解

量化分析报告通常需要在一个图表中展示多个维度的信息。Matplotlib提供了灵活的多子图布局功能。

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 模拟数据
np.random.seed(42)
n_days = 252
dates = pd.date_range('2023-01-01', periods=n_days, freq='B')
close = pd.Series(
    100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.02, n_days))),
    index=dates
)
daily_ret = close.pct_change().dropna()

# 计算指标
ma20 = close.rolling(20).mean()
ma60 = close.rolling(60).mean()
vol20 = daily_ret.rolling(20).std() * np.sqrt(252)
cum_ret = (1 + daily_ret).cumprod()
drawdown = (cum_ret - cum_ret.cummax()) / cum_ret.cummax()

# ============================================================
# 使用GridSpec创建复杂布局
# ============================================================

fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(4, 2, height_ratios=[3, 1.5, 1.5, 1.5], hspace=0.35, wspace=0.3)

# 子图1：价格与均线（占满两列）
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(close.index, close, label='Price', color='black', linewidth=1)
ax1.plot(ma20.index, ma20, label='MA20', color='blue', linewidth=1)
ax1.plot(ma60.index, ma60, label='MA60', color='red', linewidth=1)
ax1.set_title('Quantitative Analysis Dashboard', fontsize=16, fontweight='bold')
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_ylabel('Price ($)')

# 子图2：收益率分布
ax2 = fig.add_subplot(gs[1, 0])
ax2.hist(daily_ret, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')
ax2.axvline(daily_ret.mean(), color='red', linestyle='--', label=f'Mean={daily_ret.mean():.4f}')
ax2.set_title('Return Distribution', fontsize=12)
ax2.set_xlabel('Daily Return')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# 子图3：波动率
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(vol20.index, vol20, color='orange', linewidth=1.5)
ax3.fill_between(vol20.index, 0, vol20, alpha=0.2, color='orange')
ax3.set_title('20-Day Annualized Volatility', fontsize=12)
ax3.set_ylabel('Volatility')
ax3.grid(True, alpha=0.3)

# 子图4：累积收益
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(cum_ret.index, cum_ret, color='green', linewidth=1.5)
ax4.fill_between(cum_ret.index, 1, cum_ret, alpha=0.1, color='green')
ax4.set_title('Cumulative Returns', fontsize=12)
ax4.set_ylabel('Cumulative Return')
ax4.grid(True, alpha=0.3)

# 子图5：回撤
ax5 = fig.add_subplot(gs[2, 1])
ax5.fill_between(drawdown.index, 0, drawdown, alpha=0.4, color='red')
ax5.plot(drawdown.index, drawdown, color='red', linewidth=0.8)
ax5.set_title('Drawdown', fontsize=12)
ax5.set_ylabel('Drawdown')
ax5.grid(True, alpha=0.3)

# 子图6：滚动统计
ax6 = fig.add_subplot(gs[3, :])
rolling_mean = daily_ret.rolling(20).mean()
rolling_std = daily_ret.rolling(20).std()
ax6.plot(rolling_mean.index, rolling_mean, label='Rolling Mean', color='blue', linewidth=1)
ax6.plot(rolling_std.index, rolling_std, label='Rolling Std', color='red', linewidth=1)
ax6.axhline(0, color='black', linewidth=0.5)
ax6.set_title('Rolling Statistics (20-day)', fontsize=12)
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.3)
ax6.set_xlabel('Date')

plt.savefig('quant_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 1.3.5 练习题与参考答案

#### 练习题

**练习1.9**：绘制一个包含4个子图的量化仪表盘：价格走势+布林带、日收益率分布、20日滚动波动率、累积收益曲线。

**练习1.10**：使用matplotlib绘制5只股票的收益率相关系数热力图，要求在格子中标注数值，使用RdBu_r配色。

#### 参考答案

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=252, freq='B')
n = 5
prices = pd.DataFrame(
    100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.02, (252, n)))),
    index=dates, columns=[f'Stock_{i}' for i in range(n)])
daily_ret = prices.pct_change().dropna()

# 练习1.9
fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 2, hspace=0.3, wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])
col = prices.columns[0]
ma = prices[col].rolling(20).mean()
std = prices[col].rolling(20).std()
ax1.plot(prices.index, prices[col], label='Price')
ax1.plot(ma.index, ma, label='MA20')
ax1.fill_between(ma.index, ma-2*std, ma+2*std, alpha=0.1)
ax1.set_title(f'{col} Bollinger Bands')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(daily_ret[col], bins=50, density=True, alpha=0.7)
ax2.set_title(f'{col} Return Distribution')
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(gs[1, 0])
vol = daily_ret[col].rolling(20).std() * np.sqrt(252)
ax3.plot(vol.index, vol, color='orange')
ax3.set_title('20-Day Rolling Volatility')
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
cum = (1 + daily_ret[col]).cumprod()
ax4.plot(cum.index, cum, color='green')
ax4.set_title('Cumulative Returns')
ax4.grid(True, alpha=0.3)
plt.savefig('exercise_1_9.png', dpi=150)
plt.show()

# 练习1.10
fig, ax = plt.subplots(figsize=(8, 6))
corr = daily_ret.corr()
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45)
ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center')
plt.colorbar(im, ax=ax, label='Correlation')
ax.set_title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('exercise_1_10.png', dpi=150)
plt.show()
```

---

## 1.4 面向对象编程在量化中的应用

### 1.4.1 策略基类设计

#### 概念讲解

面向对象编程（OOP）是构建可复用量化系统的核心方法。通过设计良好的类层次结构，我们可以实现策略的模块化开发、组合和回测。

**量化系统核心类设计**：

```
Strategy (抽象基类)
  |-- MACrossStrategy (均线交叉)
  |-- RSIStrategy (RSI策略)
  |-- BollingerStrategy (布林带策略)
  |-- MACDStrategy (MACD策略)
  |-- MomentumStrategy (动量策略)

SignalGenerator (信号生成器)
  - 生成买入/卖出信号

BacktestEngine (回测引擎)
  - 驱动策略回测
  - 计算绩效指标

PortfolioManager (组合管理器)
  - 持仓管理
  - 风险控制
```

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 数据类定义
# ============================================================

class SignalType(Enum):
    """交易信号类型"""
    BUY = 1
    SELL = -1
    HOLD = 0

@dataclass
class Signal:
    """交易信号"""
    date: pd.Timestamp
    signal_type: SignalType
    price: float
    strength: float = 1.0  # 信号强度 [0, 1]
    reason: str = ''

    def __repr__(self):
        return (f"Signal(date={self.date.date()}, type={self.signal_type.name}, "
                f"price={self.price:.2f}, strength={self.strength:.2f})")

@dataclass
class Position:
    """持仓信息"""
    symbol: str
    quantity: int = 0
    avg_price: float = 0.0
    current_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def pnl(self) -> float:
        return self.quantity * (self.current_price - self.avg_price)

    @property
    def pnl_pct(self) -> float:
        if self.avg_price == 0:
            return 0.0
        return (self.current_price - self.avg_price) / self.avg_price

    def __repr__(self):
        return (f"Position({self.symbol}: qty={self.quantity}, "
                f"avg={self.avg_price:.2f}, pnl={self.pnl:.2f})")

@dataclass
class Trade:
    """交易记录"""
    date: pd.Timestamp
    symbol: str
    side: str  # 'BUY' or 'SELL'
    quantity: int
    price: float
    commission: float = 0.0

    def __repr__(self):
        return (f"Trade({self.date.date()}, {self.side} {self.symbol} "
                f"{self.quantity}@{self.price:.2f})")

# ============================================================
# 2. 策略抽象基类
# ============================================================

class Strategy(ABC):
    """
    量化交易策略抽象基类
    
    所有具体策略必须继承此类并实现 generate_signals 方法
    """
    
    def __init__(self, name: str = 'Strategy'):
        self.name = name
        self.signals: List[Signal] = []
        self.params: Dict = {}
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        """
        根据市场数据生成交易信号
        
        参数:
            data: DataFrame, 至少包含 'Close' 列和日期索引
        
        返回:
            List[Signal]: 交易信号列表
        """
        pass
    
    def set_params(self, **kwargs):
        """设置策略参数"""
        self.params.update(kwargs)
    
    def get_signal_dataframe(self) -> pd.DataFrame:
        """将信号列表转换为DataFrame"""
        if not self.signals:
            return pd.DataFrame()
        return pd.DataFrame([{
            'date': s.date, 'type': s.signal_type.name,
            'price': s.price, 'strength': s.strength, 'reason': s.reason
        } for s in self.signals])

# ============================================================
# 3. 具体策略实现
# ============================================================

class MACrossStrategy(Strategy):
    """
    均线交叉策略
    - 快线上穿慢线 -> 买入信号
    - 快线下穿慢线 -> 卖出信号
    """
    
    def __init__(self, fast_window=5, slow_window=20):
        super().__init__(name=f'MA_Cross_{fast_window}_{slow_window}')
        self.fast_window = fast_window
        self.slow_window = slow_window
    
    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        self.signals = []
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        
        fast_ma = close.rolling(self.fast_window).mean()
        slow_ma = close.rolling(self.slow_window).mean()
        
        # 计算交叉信号
        golden_cross = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        death_cross = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        
        for date in data.index:
            if pd.isna(fast_ma.get(date)) or pd.isna(slow_ma.get(date)):
                continue
            price = close.get(date)
            if golden_cross.get(date, False):
                strength = min(abs(fast_ma[date] - slow_ma[date]) / slow_ma[date] * 100, 1.0)
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.BUY, price=price,
                    strength=strength, reason='Golden Cross'
                ))
            elif death_cross.get(date, False):
                strength = min(abs(slow_ma[date] - fast_ma[date]) / slow_ma[date] * 100, 1.0)
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.SELL, price=price,
                    strength=strength, reason='Death Cross')
                ))
        return self.signals

class RSIStrategy(Strategy):
    """
    RSI策略
    - RSI < oversold -> 买入信号
    - RSI > overbought -> 卖出信号
    """
    
    def __init__(self, period=14, oversold=30, overbought=70):
        super().__init__(name=f'RSI_{period}')
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        self.signals = []
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        avg_gain = gain.rolling(self.period).mean()
        avg_loss = loss.rolling(self.period).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100 - 100 / (1 + rs)
        
        rsi_prev = rsi.shift(1)
        for date in data.index:
            if pd.isna(rsi.get(date)) or pd.isna(rsi_prev.get(date)):
                continue
            price = close.get(date)
            if rsi_prev[date] >= self.oversold and rsi[date] < self.oversold:
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.BUY, price=price,
                    strength=(self.oversold - rsi[date]) / self.oversold,
                    reason=f'RSI={rsi[date]:.1f} < {self.oversold}'
                ))
            elif rsi_prev[date] <= self.overbought and rsi[date] > self.overbought:
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.SELL, price=price,
                    strength=(rsi[date] - self.overbought) / (100 - self.overbought),
                    reason=f'RSI={rsi[date]:.1f} > {self.overbought}'
                ))
        return self.signals

class BollingerStrategy(Strategy):
    """
    布林带策略
    - 价格触及下轨 -> 买入（超卖）
    - 价格触及上轨 -> 卖出（超买）
    """
    
    def __init__(self, window=20, num_std=2):
        super().__init__(name=f'Bollinger_{window}_{num_std}')
        self.window = window
        self.num_std = num_std
    
    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        self.signals = []
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        ma = close.rolling(self.window).mean()
        std = close.rolling(self.window).std()
        upper = ma + self.num_std * std
        lower = ma - self.num_std * std
        
        for date in data.index:
            if pd.isna(ma.get(date)):
                continue
            price = close.get(date)
            if price <= lower[date]:
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.BUY, price=price,
                    strength=abs(price - lower[date]) / std[date] / self.num_std,
                    reason='Touch Lower Band'
                ))
            elif price >= upper[date]:
                self.signals.append(Signal(
                    date=date, signal_type=SignalType.SELL, price=price,
                    strength=abs(price - upper[date]) / std[date] / self.num_std,
                    reason='Touch Upper Band'
                ))
        return self.signals
```

### 1.4.2 信号生成器类

```python
class SignalGenerator:
    """
    信号生成器：组合多个策略的信号
    """
    
    def __init__(self, strategies: List[Strategy] = None):
        self.strategies = strategies or []
        self.combined_signals: pd.DataFrame = pd.DataFrame()
    
    def add_strategy(self, strategy: Strategy):
        self.strategies.append(strategy)
    
    def generate_all(self, data: pd.DataFrame) -> pd.DataFrame:
        """运行所有策略并合并信号"""
        all_signals = []
        for strategy in self.strategies:
            signals = strategy.generate_signals(data)
            for s in signals:
                all_signals.append({
                    'date': s.date, 'strategy': strategy.name,
                    'type': s.signal_type.value, 'price': s.price,
                    'strength': s.strength, 'reason': s.reason
                })
        self.combined_signals = pd.DataFrame(all_signals)
        if not self.combined_signals.empty:
            self.combined_signals = self.combined_signals.sort_values('date').reset_index(drop=True)
        return self.combined_signals
    
    def get_consensus(self, date: pd.Timestamp) -> int:
        """获取某日所有策略的综合信号"""
        if self.combined_signals.empty:
            return 0
        day_signals = self.combined_signals[self.combined_signals['date'] == date]
        if day_signals.empty:
            return 0
        return int(np.sign(day_signals['type'].sum()))

# 使用示例
print('=== 信号生成器示例 ===')
sg = SignalGenerator([
    MACrossStrategy(fast_window=5, slow_window=20),
    RSIStrategy(period=14, oversold=30, overbought=70),
    BollingerStrategy(window=20, num_std=2)
])
print(f'注册策略数: {len(sg.strategies)}')
for s in sg.strategies:
    print(f'  - {s.name}')
```

### 1.4.3 回测引擎类框架

```python
@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float = 0.0
    annual_return: float = 0.0
    annual_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    profit_loss_ratio: float = 0.0
    total_trades: int = 0
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    
    def summary(self) -> str:
        return (f"Backtest Result: Return={self.total_return:.2%}, "
                f"Sharpe={self.sharpe_ratio:.2f}, MaxDD={self.max_drawdown:.2%}, "
                f"Trades={self.total_trades}, WinRate={self.win_rate:.2%}")

class BacktestEngine:
    """
    回测引擎
    
    功能:
    - 驱动策略生成信号
    - 执行交易（模拟）
    - 计算绩效指标
    """
    
    def __init__(self, initial_capital: float = 100000, commission: float = 0.001):
        self.initial_capital = initial_capital
        self.commission = commission  # 手续费率
        self.cash = initial_capital
        self.position = Position(symbol='STOCK')
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[pd.Timestamp, float]] = []
    
    def run(self, strategy: Strategy, data: pd.DataFrame) -> BacktestResult:
        """运行回测"""
        signals = strategy.generate_signals(data)
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        
        for date in data.index:
            price = close.get(date)
            self.position.current_price = price
            equity = self.cash + self.position.market_value
            self.equity_curve.append((date, equity))
            
            # 检查是否有信号
            day_signals = [s for s in signals if s.date == date]
            for signal in day_signals:
                self._execute_signal(signal, date, price)
        
        return self._compute_result(len(data))
    
    def _execute_signal(self, signal: Signal, date, price):
        """执行信号"""
        if signal.signal_type == SignalType.BUY and self.position.quantity == 0:
            # 全仓买入
            qty = int(self.cash / (price * (1 + self.commission)))
            if qty > 0:
                cost = qty * price * (1 + self.commission)
                self.position.quantity = qty
                self.position.avg_price = price
                self.cash -= cost
                self.trades.append(Trade(
                    date=date, symbol='STOCK', side='BUY',
                    quantity=qty, price=price,
                    commission=qty * price * self.commission)
                ))
        elif signal.signal_type == SignalType.SELL and self.position.quantity > 0:
            # 全仓卖出
            qty = self.position.quantity
            revenue = qty * price * (1 - self.commission)
            self.cash += revenue
            self.trades.append(Trade(
                date=date, symbol='STOCK', side='SELL',
                quantity=qty, price=price,
                commission=qty * price * self.commission)
            ))
            self.position.quantity = 0
            self.position.avg_price = 0.0
    
    def _compute_result(self, n_days: int) -> BacktestResult:
        """计算回测结果"""
        eq = pd.Series([e[1] for e in self.equity_curve],
                      index=[e[0] for e in self.equity_curve])
        returns = eq.pct_change().dropna()
        
        total_ret = (eq.iloc[-1] / eq.iloc[0]) - 1
        ann_ret = returns.mean() * 252 if len(returns) > 0 else 0
        ann_vol = returns.std() * np.sqrt(252) if len(returns) > 0 else 0
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        
        cum_max = eq.cummax()
        drawdown = (eq - cum_max) / cum_max
        max_dd = drawdown.min()
        
        # 交易统计
        round_trades = len(self.trades) // 2
        wins = sum(1 for i in range(0, len(self.trades)-1, 2)
                 if i+1 < len(self.trades) and self.trades[i+1].price > self.trades[i].price)
        win_rate = wins / round_trades if round_trades > 0 else 0
        
        return BacktestResult(
            total_return=total_ret, annual_return=ann_ret,
            annual_volatility=ann_vol, sharpe_ratio=sharpe,
            max_drawdown=max_dd, calmar_ratio=ann_ret/abs(max_dd) if max_dd != 0 else 0,
            win_rate=win_rate, total_trades=len(self.trades),
            trades=self.trades, equity_curve=eq)
        )

# ============================================================
# 回测示例
# ============================================================

np.random.seed(42)
n_days = 500
dates = pd.date_range('2023-01-01', periods=n_days, freq='B')
close = pd.Series(
    100 * np.exp(np.cumsum(np.random.normal(0.0003, 0.02, n_days))),
    index=dates, name='Close'
)
data = pd.DataFrame({'Close': close})

strategy = MACrossStrategy(fast_window=10, slow_window=50)
engine = BacktestEngine(initial_capital=100000, commission=0.001)
result = engine.run(strategy, data)

print(result.summary())
print(f'\n交易记录（前10笔）:')
for t in result.trades[:10]:
    print(f'  {t}')
```

### 1.4.4 组合管理器类

```python
class PortfolioManager:
    """
    组合管理器：管理多资产组合
    """
    
    def __init__(self, initial_capital: float = 1000000):
        self.capital = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.history: List[dict] = []
    
    def buy(self, symbol: str, quantity: int, price: float, date: pd.Timestamp):
        """买入"""
        cost = quantity * price
        if cost > self.capital:
            quantity = int(self.capital / price)
            cost = quantity * price
        if quantity <= 0:
            return
        
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
        pos = self.positions[symbol]
        total_cost = pos.avg_price * pos.quantity + cost
        total_qty = pos.quantity + quantity
        pos.avg_price = total_cost / total_qty if total_qty > 0 else 0
        pos.quantity = total_qty
        self.capital -= cost
        self.trades.append(Trade(date, symbol, 'BUY', quantity, price))
    
    def sell(self, symbol: str, quantity: int, price: float, date: pd.Timestamp):
        """卖出"""
        if symbol not in self.positions:
            return
        pos = self.positions[symbol]
        quantity = min(quantity, pos.quantity)
        if quantity <= 0:
            return
        revenue = quantity * price
        pos.quantity -= quantity
        if pos.quantity == 0:
            pos.avg_price = 0.0
        self.capital += revenue
        self.trades.append(Trade(date, symbol, 'SELL', quantity, price))
    
    def total_equity(self, prices: Dict[str, float]) -> float:
        """计算总权益"""
        equity = self.capital
        for symbol, pos in self.positions.items():
            if symbol in prices:
                pos.current_price = prices[symbol]
                equity += pos.market_value
        return equity
    
    def portfolio_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """计算组合权重"""
        total = self.total_equity(prices)
        if total == 0:
            return {}
        weights = {'cash': self.capital / total}
        for symbol, pos in self.positions.items():
            if symbol in prices:
                weights[symbol] = pos.market_value / total
        return weights
    
    def summary(self, prices: Dict[str, float]) -> str:
        total = self.total_equity(prices)
        pnl = total - 1000000  # 假设初始100万
        return (f"Portfolio: Equity={total:.2f}, PnL={pnl:.2f}, "
                f"Positions={len(self.positions)}, Trades={len(self.trades)}")

# 使用示例
print('=== 组合管理器示例 ===')
pm = PortfolioManager(initial_capital=1000000)
pm.buy('AAPL', 100, 180, pd.Timestamp('2024-01-15'))
pm.buy('MSFT', 50, 370, pd.Timestamp('2024-01-15'))
pm.sell('AAPL', 50, 190, pd.Timestamp('2024-02-01'))
prices = {'AAPL': 195, 'MSFT': 380}
print(pm.summary(prices))
print('权重:', pm.portfolio_weights(prices))
```

### 1.4.5 练习题与参考答案

#### 练习题

**练习1.11**：实现一个MACD策略类（继承Strategy基类），当MACD线上穿Signal线时产生买入信号，下穿时产生卖出信号。

**练习1.12**：实现一个动量策略类，当过去N日收益率大于阈值时买入，小于负阈值时卖出。

**练习1.13**：扩展BacktestEngine，支持止损功能：当持仓亏损超过指定百分比时自动平仓。

#### 参考答案

```python
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

# 练习1.11: MACD策略
class MACDStrategy(Strategy if 'Strategy' in dir() else ABC):
    def __init__(self, fast=12, slow=26, signal=9):
        if hasattr(super(), '__init__'):
            super().__init__(name=f'MACD_{fast}_{slow}_{signal}')
        self.fast = fast
        self.slow = slow
        self.signal_period = signal
    
    def generate_signals(self, data):
        signals = []
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        ema_fast = close.ewm(span=self.fast).mean()
        ema_slow = close.ewm(span=self.slow).mean()
        macd = ema_fast - ema_slow
        sig = macd.ewm(span=self.signal_period).mean()
        
        for date in data.index:
            if pd.isna(macd.get(date)) or pd.isna(sig.get(date)):
                continue
            price = close.get(date)
            if macd[date] > sig[date] and macd.shift(1).get(date, 0) <= sig.shift(1).get(date, 0):
                signals.append({'date': date, 'type': 'BUY', 'price': price})
            elif macd[date] < sig[date] and macd.shift(1).get(date, 0) >= sig.shift(1).get(date, 0):
                signals.append({'date': date, 'type': 'SELL', 'price': price})
        return signals

# 练习1.12: 动量策略
class MomentumStrategy(Strategy if 'Strategy' in dir() else ABC):
    def __init__(self, lookback=20, buy_threshold=0.05, sell_threshold=-0.05):
        if hasattr(super(), '__init__'):
            super().__init__(name=f'Momentum_{lookback}')
        self.lookback = lookback
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
    
    def generate_signals(self, data):
        signals = []
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        momentum = close.pct_change(self.lookback)
        
        for date in data.index:
            if pd.isna(momentum.get(date)):
                continue
            price = close.get(date)
            m = momentum[date]
            if m > self.buy_threshold:
                signals.append({'date': date, 'type': 'BUY', 'price': price})
            elif m < self.sell_threshold:
                signals.append({'date': date, 'type': 'SELL', 'price': price})
        return signals

print('练习1.11-1.12 策略类实现完成')

# 练习1.13: 止损回测引擎
class StopLossBacktestEngine:
    def __init__(self, initial_capital=100000, commission=0.001, stop_loss_pct=0.05):
        self.initial_capital = initial_capital
        self.commission = commission
        self.stop_loss_pct = stop_loss_pct  # 止损百分比
        self.cash = initial_capital
        self.qty = 0
        self.avg_price = 0.0
        self.trades = []
        self.equity = []
    
    def run(self, strategy, data):
        signals = strategy.generate_signals(data)
        close = data['Close'] if 'Close' in data.columns else data.iloc[:, 0]
        signal_dict = {s['date']: s for s in signals}
        
        for date in data.index:
            price = close.get(date)
            equity = self.cash + self.qty * price
            self.equity.append((date, equity))
            
            # 检查止损
            if self.qty > 0 and self.avg_price > 0:
                pnl_pct = (price - self.avg_price) / self.avg_price
                if pnl_pct <= -self.stop_loss_pct:
                    revenue = self.qty * price * (1 - self.commission)
                    self.cash += revenue
                    self.trades.append({'date': date, 'side': 'STOP_LOSS', 'qty': self.qty, 'price': price})
                    self.qty = 0
                    self.avg_price = 0.0
                    continue
            
            # 执行信号
            if date in signal_dict:
                sig = signal_dict[date]
                if sig['type'] == 'BUY' and self.qty == 0:
                    qty = int(self.cash / (price * (1 + self.commission)))
                    if qty > 0:
                        self.cash -= qty * price * (1 + self.commission)
                        self.qty = qty
                        self.avg_price = price
                elif sig['type'] == 'SELL' and self.qty > 0:
                    self.cash += self.qty * price * (1 - self.commission)
                    self.trades.append({'date': date, 'side': 'SELL', 'qty': self.qty, 'price': price})
                    self.qty = 0
                    self.avg_price = 0.0
        
        eq_series = pd.Series([e[1] for e in self.equity], index=[e[0] for e in self.equity])
        total_ret = (eq_series.iloc[-1] / eq_series.iloc[0]) - 1
        print(f'止损回测结果: 总收益={total_ret:.2%}, 交易次数={len(self.trades)}')
        return eq_series

print('\n练习1.13 止损回测引擎实现完成')
```
---

# Module 2: 随机微积分与衍生品定价

> Module 2 是CQF课程的核心数学基础。随机微积分是现代金融理论的数学基石，Black-Scholes期权定价模型、蒙特卡洛模拟方法等都与随机微积分密切相关。本模块将从概率论基础出发，逐步引入布朗运动、伊藤引理、Black-Scholes模型、二叉树模型和隐含波动率等核心概念。

---

## 2.1 概率论基础回顾

### 2.1.1 随机变量与概率分布

#### 概念讲解

概率论是量化金融的数学基础。在金融建模中，资产价格、收益率、违约事件等都被建模为随机变量。

**随机变量的分类**：

| 类型 | 定义 | 金融示例 |
|------|------|---------|
| 离散型 | 取有限或可列个值 | 违约（是/否）、跳跃次数 |
| 连续型 | 取连续区间上的值 | 资产价格、收益率 |

**常用连续概率分布**：

1. **均匀分布** $U(a, b)$：在区间 $[a, b]$ 上等概率取值
   - PDF: $f(x) = \frac{1}{b-a}$, $x \in [a, b]$
   - $E[X] = \frac{a+b}{2}$, $\text{Var}(X) = \frac{(b-a)^2}{12}$

2. **正态分布** $N(\mu, \sigma^2)$：最重要的连续分布
   - PDF: $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$
   - $E[X] = \mu$, $\text{Var}(X) = \sigma^2$
   - 标准正态: $Z = \frac{X - \mu}{\sigma} \sim N(0, 1)$

3. **对数正态分布**：如果 $\ln X \sim N(\mu, \sigma^2)$，则 $X \sim \text{LogNormal}(\mu, \sigma^2)$
   - PDF: $f(x) = \frac{1}{x\sigma\sqrt{2\pi}} e^{-\frac{(\ln x - \mu)^2}{2\sigma^2}}$, $x > 0$
   - $E[X] = e^{\mu + \sigma^2/2}$
   - $\text{Var}(X) = e^{2\mu + \sigma^2}(e^{\sigma^2} - 1)$
   - **金融意义**：如果对数收益率服从正态分布，则资产价格服从对数正态分布

4. **Student's t分布** $t(\nu)$：厚尾分布，用于建模极端事件
   - 自由度 $\nu$ 越小，尾部越厚
   - $\nu \to \infty$ 时趋近于正态分布

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. 概率分布的PDF和CDF
# ============================================================

x = np.linspace(-5, 5, 1000)

# 标准正态分布
pdf_normal = stats.norm.pdf(x, 0, 1)
cdf_normal = stats.norm.cdf(x, 0, 1)

print('标准正态分布关键值:')
print(f'  P(X < 0) = {stats.norm.cdf(0):.4f}')
print(f'  P(X < 1.96) = {stats.norm.cdf(1.96):.4f}')
print(f'  P(-1.96 < X < 1.96) = {stats.norm.cdf(1.96) - stats.norm.cdf(-1.96):.4f}')
print(f'  P(|X| > 2) = {2 * (1 - stats.norm.cdf(2)):.4f}')

# 分位数函数（PPF：Percent Point Function）
print(f'\n分位数函数:')
print(f'  5%分位数: {stats.norm.ppf(0.05):.4f}')
print(f'  95%分位数: {stats.norm.ppf(0.95):.4f}')
print(f'  99%分位数: {stats.norm.ppf(0.99):.4f}')

# ============================================================
# 2. 对数正态分布与资产价格
# ============================================================

# 如果 ln(S_T) ~ N(mu, sigma^2)
mu = 0.1   # 对数收益均值
sigma = 0.3  # 对数收益标准差

# 价格的期望和方差
E_S = np.exp(mu + sigma**2 / 2)
Var_S = np.exp(2*mu + sigma**2) * (np.exp(sigma**2) - 1)
print(f'\n对数正态分布 (mu={mu}, sigma={sigma}):')
print(f'  E[S] = {E_S:.4f}')
print(f'  Var[S] = {Var_S:.4f}')
print(f'  Std[S] = {np.sqrt(Var_S):.4f}')

# 模拟验证
n_sim = 100000
log_returns = np.random.normal(mu, sigma, n_sim)
prices = np.exp(log_returns)
print(f'\n模拟验证 (n={n_sim}):')
print(f'  E[S] = {prices.mean():.4f} (理论: {E_S:.4f})')
print(f'  Std[S] = {prices.std():.4f} (理论: {np.sqrt(Var_S):.4f})')

# ============================================================
# 3. t分布 vs 正态分布（厚尾性）
# ============================================================

x = np.linspace(-5, 5, 1000)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# PDF比较
for nu in [3, 5, 10, 30]:
    axes[0].plot(x, stats.t.pdf(x, df=nu), label=f't(df={nu})', linewidth=1.5)
axes[0].plot(x, stats.norm.pdf(x), label='Normal', linewidth=2, color='black', linestyle='--')
axes[0].set_title('PDF: t-distribution vs Normal', fontsize=14)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 尾部比较（对数尺度）
x_tail = np.linspace(3, 6, 100)
axes[1].semilogy(x_tail, 1 - stats.norm.cdf(x_tail), label='Normal', linewidth=2)
for nu in [3, 5, 10]:
    axes[1].semilogy(x_tail, 1 - stats.t.cdf(x_tail, df=nu), label=f't(df={nu})', linewidth=1.5)
axes[1].set_title('Tail Probability (log scale)', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('distribution_comparison.png', dpi=150)
plt.show()

# ============================================================
# 4. 金融收益率分布的实证特征
# ============================================================

# 模拟股票日收益率
np.random.seed(42)
n_days = 252 * 10  # 10年数据
true_returns = np.random.normal(0.0005, 0.02, n_days)

# 添加厚尾（混合正态）
shock = np.random.normal(0, 0.05, n_days) * (np.random.uniform(0, 1, n_days) < 0.05)
empirical_returns = true_returns + shock

# 正态性检验
jb_stat, jb_pval = stats.jarque_bera(empirical_returns)
sw_stat, sw_pval = stats.shapiro(empirical_returns[:5000])
skew = stats.skew(empirical_returns)
kurt = stats.kurtosis(empirical_returns)  # 超额峰度

print(f'\n收益率分布统计特征:')
print(f'  均值: {empirical_returns.mean():.6f}')
print(f'  标准差: {empirical_returns.std():.6f}')
print(f'  偏度: {skew:.4f} (正态=0)')
print(f'  超额峰度: {kurt:.4f} (正态=0)')
print(f'  Jarque-Bera: stat={jb_stat:.2f}, p={jb_pval:.4e}')
print(f'  Shapiro-Wilk: stat={sw_stat:.4f}, p={sw_pval:.4e}')
print(f'  正态性结论: {"拒绝正态假设" if jb_pval < 0.05 else "不能拒绝正态假设"}')
```

### 2.1.2 期望、方差、协方差

#### 概念讲解

**期望（Expected Value）**：随机变量的"平均值"

- 离散型: $E[X] = \sum_i x_i P(X = x_i)$
- 连续型: $E[X] = \int_{-\infty}^{+\infty} x f(x) dx$
- 期望的线性性: $E[aX + bY] = aE[X] + bE[Y]$（无论X, Y是否独立）

**方差（Variance）**：衡量随机变量的离散程度

- $\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$
- $\text{Var}(aX + b) = a^2 \text{Var}(X)$

**协方差（Covariance）**：衡量两个随机变量的线性关系

- $\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]$
- $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y)$
- 相关系数: $\rho_{XY} = \frac{\text{Cov}(X, Y)}{\sqrt{\text{Var}(X)\text{Var}(Y)}}$

**金融应用**：
- 组合方差: $\sigma_p^2 = w^T \Sigma w = \sum_i \sum_j w_i w_j \sigma_{ij}$
- 组合收益: $\mu_p = w^T \mu = \sum_i w_i \mu_i$
- 夏普比率: $SR = \frac{\mu_p - r_f}{\sigma_p}$

```python
import numpy as np
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. 期望和方差的计算与验证
# ============================================================

# 理论计算
mu, sigma = 0.0005, 0.02  # 日收益率参数
print('理论值:')
print(f'  E[R] = {mu}')
print(f'  Var[R] = {sigma**2:.6f}')
print(f'  Std[R] = {sigma:.4f}')

# 年化
ann_mu = mu * 252
ann_sigma = sigma * np.sqrt(252)
print(f'\n年化:')
print(f'  E[R_ann] = {ann_mu:.4f}')
print(f'  Std[R_ann] = {ann_sigma:.4f}')

# 模拟验证
n_sim = 100000
sim_returns = np.random.normal(mu, sigma, n_sim)
print(f'\n模拟验证 (n={n_sim}):')
print(f'  E[R] = {sim_returns.mean():.6f} (理论: {mu})')
print(f'  Var[R] = {sim_returns.var():.6f} (理论: {sigma**2:.6f})')
print(f'  Std[R] = {sim_returns.std():.6f} (理论: {sigma})')

# ============================================================
# 2. 协方差矩阵与组合风险
# ============================================================

# 两资产案例
mu1, mu2 = 0.08, 0.12  # 年化收益
sigma1, sigma2 = 0.15, 0.25  # 年化波动
rho = 0.3  # 相关系数

# 协方差
cov_12 = rho * sigma1 * sigma2
print(f'\n两资产参数:')
print(f'  资产1: mu={mu1}, sigma={sigma1}')
print(f'  资产2: mu={mu2}, sigma={sigma2}')
print(f'  相关系数: {rho}')
print(f'  协方差: {cov_12:.6f}')

# 不同权重下的组合风险
weights = np.linspace(0, 1, 100)
port_returns = weights * mu1 + (1 - weights) * mu2
port_vols = np.sqrt(
    weights**2 * sigma1**2 +
    (1-weights)**2 * sigma2**2 +
    2 * weights * (1-weights) * cov_12
)
sharpe = (port_returns - 0.03) / port_vols

# 最小方差组合
w_minvar = (sigma2**2 - cov_12) / (sigma1**2 + sigma2**2 - 2*cov_12)
minvar_vol = np.sqrt(
    w_minvar**2 * sigma1**2 + (1-w_minvar)**2 * sigma2**2 + 2*w_minvar*(1-w_minvar)*cov_12
)
print(f'\n最小方差组合: w1={w_minvar:.4f}, w2={1-w_minvar:.4f}')
print(f'  组合波动率: {minvar_vol:.4f}')

# 多资产推广
n_assets = 5
mu_vec = np.array([0.08, 0.10, 0.12, 0.09, 0.11])
sigma_vec = np.array([0.15, 0.20, 0.25, 0.18, 0.22])
corr_matrix = np.array([
    [1.0, 0.3, 0.2, 0.5, 0.1],
    [0.3, 1.0, 0.4, 0.3, 0.2],
    [0.2, 0.4, 1.0, 0.1, 0.3],
    [0.5, 0.3, 0.1, 1.0, 0.4],
    [0.1, 0.2, 0.3, 0.4, 1.0]
])

# 协方差矩阵 = D @ C @ D (D为对角标准差矩阵)
D = np.diag(sigma_vec)
cov_matrix = D @ corr_matrix @ D
print(f'\n协方差矩阵:\n{cov_matrix.round(6)}')

# 等权组合
w_eq = np.ones(n_assets) / n_assets
port_mu = w_eq @ mu_vec
port_sigma = np.sqrt(w_eq @ cov_matrix @ w_eq)
print(f'\n等权组合: E[R]={port_mu:.4f}, sigma={port_sigma:.4f}')
print(f'夏普比率: {(port_mu - 0.03) / port_sigma:.4f}')
```

### 2.1.3 正态分布与对数正态分布

#### 概念讲解

**正态分布假设在金融中的核心地位**：

1. **对数收益率假设**：假设资产的对数收益率 $r = \ln(S_t / S_{t-1})$ 服从正态分布
2. **价格分布**：如果对数收益率服从正态分布，则价格服从对数正态分布
3. **可加性**：多期对数收益率是单期对数收益率之和，正态分布具有可加性

**关键关系推导**：

设 $S_0$ 为初始价格，$r_t = \ln(S_t/S_{t-1}) \sim N(\mu, \sigma^2)$

则 $T$ 期后的价格：
$$S_T = S_0 \cdot e^{\sum_{t=1}^{T} r_t} = S_0 \cdot e^{R_T}$$

其中 $R_T = \sum_{t=1}^{T} r_t \sim N(T\mu, T\sigma^2)$（正态分布可加性）

因此 $S_T = S_0 \cdot e^{R_T}$ 服从对数正态分布：
- $E[S_T] = S_0 \cdot e^{T\mu + T\sigma^2/2}$
- $\text{Var}[S_T] = S_0^2 \cdot e^{2T\mu + T\sigma^2}(e^{T\sigma^2} - 1)$

**注意**：$E[S_T] \neq S_0 \cdot e^{T\mu}$，这是因为Jensen不等式：$E[e^X] > e^{E[X]}$（当 $\text{Var}(X) > 0$）

```python
import numpy as np
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. 正态 vs 对数正态：价格建模
# ============================================================

S0 = 100
mu_daily = 0.0005  # 日对数收益均值
sigma_daily = 0.02  # 日对数收益标准差
T = 252  # 一年交易日

# 多期对数收益
R_T = np.random.normal(T * mu_daily, np.sqrt(T) * sigma_daily, 100000)
S_T = S0 * np.exp(R_T)

# 理论值
E_ST_theory = S0 * np.exp(T * mu_daily + T * sigma_daily**2 / 2)
Std_ST_theory = S0 * np.sqrt(np.exp(2*T*mu_daily + T*sigma_daily**2) * (np.exp(T*sigma_daily**2) - 1))

print('对数正态价格分布 (T=252天):')
print(f'  理论 E[S_T] = {E_ST_theory:.2f}')
print(f'  模拟 E[S_T] = {S_T.mean():.2f}')
print(f'  理论 Std[S_T] = {Std_ST_theory:.2f}')
print(f'  模拟 Std[S_T] = {S_T.std():.2f}')

# 对比：直接用 e^{T*mu}（错误方法）
wrong_mean = S0 * np.exp(T * mu_daily)
print(f'\n错误方法 E[S_T] = S0*exp(T*mu) = {wrong_mean:.2f}')
print(f'正确方法 E[S_T] = {E_ST_theory:.2f}')
print(f'差异: {E_ST_theory - wrong_mean:.2f} (来自 Jensen 不等式的修正项)')

# ============================================================
# 2. 对数收益率的可加性
# ============================================================

# 单日收益
daily_rets = np.random.normal(mu_daily, sigma_daily, (252, 10000))

# 方法1：直接求和
total_ret_sum = daily_rets.sum(axis=0)

# 方法2：累积乘积再取对数
prices = 100 * np.exp(np.cumsum(daily_rets, axis=0))
total_ret_log = np.log(prices[-1] / prices[0])

print(f'\n对数收益率可加性验证:')
print(f'  方法1 (直接求和) 均值: {total_ret_sum.mean():.6f}')
print(f'  方法2 (累积) 均值: {total_ret_log.mean():.6f}')
print(f'  两种方法一致: {np.allclose(total_ret_sum, total_ret_log)}')

# ============================================================
# 3. 简单收益率 vs 对数收益率
# ============================================================

print(f'\n简单收益率 vs 对数收益率:')
print(f'  对数收益率可加: r_{1,T} = r_1 + r_2 + ... + r_T')
print(f'  简单收益率不可加: R_{1,T} = prod(1+R_i) - 1')
print(f'  近似关系: r ≈ R (当R较小时)')
print(f'  精确关系: r = ln(1 + R)')

# 验证
simple_ret = 0.05  # 5%简单收益
log_ret = np.log(1 + simple_ret)
print(f'\n  简单收益5% -> 对数收益: {log_ret:.6f}')
print(f'  近似: {simple_ret:.6f} (误差: {abs(log_ret - simple_ret):.6e})')
```

### 2.1.4 中心极限定理

#### 概念讲解

中心极限定理（CLT）是概率论最重要的定理之一，也是许多金融模型的理论基础。

**定理表述**：设 $X_1, X_2, ..., X_n$ 为独立同分布随机变量，期望 $\mu$，方差 $\sigma^2$，则：

$$\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} N(0, 1) \quad (n \to \infty)$$

其中 $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ 为样本均值。

**金融意义**：
1. 即使单期收益率不服从正态分布，多期累积收益率也近似正态分布
2. 蒙特卡洛模拟的精度随模拟次数增加而提高，误差为 $O(1/\sqrt{n})$
3. 大数定律保证样本均值收敛到总体均值

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. CLT数值验证
# ============================================================

# 用均匀分布（非正态）验证CLT
n_experiments = 10000

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, n in enumerate([1, 2, 10, 50]):
    ax = axes[idx // 2, idx % 2]
    # 从均匀分布U(0,1)取n个样本，求均值，重复n_experiments次
    sample_means = np.random.uniform(0, 1, (n_experiments, n)).mean(axis=1)
    
    ax.hist(sample_means, bins=50, density=True, alpha=0.7, color='steelblue')
    
    # 理论正态分布
    mu_theory = 0.5  # U(0,1)的均值
    sigma_theory = 1/np.sqrt(12) / np.sqrt(n)  # U(0,1)的std/sqrt(n)
    x = np.linspace(0, 1, 200)
    ax.plot(x, stats.norm.pdf(x, mu_theory, sigma_theory), 'r-', linewidth=2, label='Normal')
    
    ax.set_title(f'CLT: n={n} (Uniform samples)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clt_demo.png', dpi=150)
plt.show()

# ============================================================
# 2. CLT在金融中的应用：收益率
# ============================================================

# 单日收益率可能不服从正态分布（厚尾）
# 但月度/年度收益率更接近正态分布

# 模拟厚尾日收益率（t分布）
daily_rets = stats.t.rvs(df=5, loc=0.0005, scale=0.02, size=(252, 10000))

# 计算不同期限的收益率
periods = [1, 5, 20, 60, 252]
print('不同期限收益率的正态性检验 (Jarque-Bera p值):')
for p in periods:
    if p == 1:
        multi_rets = daily_rets.flatten()
    else:
        # 累积p日收益
        multi_rets = np.zeros(10000)
        for j in range(10000):
            multi_rets[j] = daily_rets[:p, j].sum()
    jb_stat, jb_pval = stats.jarque_bera(multi_rets)
    print(f'  {p:3d}日: JB stat={jb_stat:.2f}, p值={jb_pval:.4f} {"正态" if jb_pval > 0.05 else "非正态"}')

# ============================================================
# 3. 蒙特卡洛精度与CLT
# ============================================================

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
n_list = [100, 1000, 10000, 100000, 1000000]

print(f'\n蒙特卡洛精度 vs 模拟次数 (欧式看涨期权):')
for n in n_list:
    Z = np.random.standard_normal(n)
    ST = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    price = np.exp(-r*T) * np.maximum(ST - K, 0).mean()
    se = np.exp(-r*T) * np.maximum(ST - K, 0).std() / np.sqrt(n)
    print(f'  n={n:>7d}: Price={price:.4f} +/- {se:.4f}')
```

### 2.1.5 练习题与参考答案

#### 练习题

**练习2.1**：证明对数正态分布的期望公式 $E[X] = e^{\mu + \sigma^2/2}$（提示：使用正态分布的矩生成函数）。

**练习2.2**：给定两只股票的年化参数：股票A ($\mu=10\%$, $\sigma=20\%$)，股票B ($\mu=15\%$, $\sigma=30\%$)，相关系数 $\rho=0.5$。求最小方差组合的权重和波动率。

**练习2.3**：用蒙特卡洛模拟验证：当 $n \to \infty$ 时，$n$ 个独立 $U(0,1)$ 均值的分布趋近 $N(0.5, 1/(12n))$。

#### 参考答案

```python
import numpy as np
from scipy import stats

# 练习2.2：最小方差组合
mu1, sigma1 = 0.10, 0.20
mu2, sigma2 = 0.15, 0.30
rho = 0.5
cov_12 = rho * sigma1 * sigma2

# 最小方差权重
w1 = (sigma2**2 - cov_12) / (sigma1**2 + sigma2**2 - 2*cov_12)
w2 = 1 - w1
port_sigma = np.sqrt(w1**2*sigma1**2 + w2**2*sigma2**2 + 2*w1*w2*cov_12)
port_mu = w1*mu1 + w2*mu2

print('练习2.2 最小方差组合:')
print(f'  w1={w1:.4f}, w2={w2:.4f}')
print(f'  组合收益: {port_mu:.4f}')
print(f'  组合波动: {port_sigma:.4f}')
print(f'  夏普比率: {(port_mu-0.03)/port_sigma:.4f}')

# 练习2.3：CLT验证
np.random.seed(42)
n_sims = 100000
for n in [10, 50, 200, 1000]:
    means = np.random.uniform(0, 1, (n_sims, n)).mean(axis=1)
    theory_mean = 0.5
    theory_std = 1 / np.sqrt(12 * n)
    jb_stat, jb_pval = stats.jarque_bera(means)
    print(f'\nn={n}: 样本均值={means.mean():.6f} (理论: {theory_mean})')
    print(f'  样本标准差={means.std():.6f} (理论: {theory_std:.6f})')
    print(f'  JB p值={jb_pval:.4f}')
```
---

## 2.2 随机过程

### 2.2.1 确定性过程 vs 随机过程

#### 概念讲解

**确定性过程**：给定初始条件和规则，未来完全确定。
- 示例：$S(t) = S_0 e^{\mu t}$（确定性增长）
- 特点：$S(t)$ 是 $t$ 的确定性函数

**随机过程（Stochastic Process）**：即使给定初始条件，未来路径也是随机的。
- 示例：$S(t) = S_0 e^{(\mu - \frac{\sigma^2}{2})t + \sigma W(t)}$（GBM）
- 特点：$S(t)$ 是时间 $t$ 和随机变量 $W(t)$ 的函数
- 每次模拟得到不同的路径，但统计性质（分布、矩）是确定的

**随机过程的分类**：

| 分类标准 | 类型 | 示例 |
|---------|------|------|
| 时间 | 连续时间 / 离散时间 | 布朗运动 / 随机游走 |
| 状态 | 连续状态 / 离散状态 | 资产价格 / 泊松过程 |
| 独立性 | 独立增量 / 马尔可夫 | 布朗运动 / GBM |

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. 确定性过程 vs 随机过程
# ============================================================

T = 1.0
n_steps = 252
t = np.linspace(0, T, n_steps + 1)
S0 = 100
mu = 0.08

# 确定性过程
S_det = S0 * np.exp(mu * t)

# 随机过程（GBM）
sigma = 0.25
n_paths = 10
dt = T / n_steps
Z = np.random.standard_normal((n_steps, n_paths))
log_S = np.log(S0) + np.cumsum((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z, axis=0)
S_stoch = np.vstack([S0 * np.ones((1, n_paths)), np.exp(log_S)])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.plot(t, S_det, 'b-', linewidth=2, label='Deterministic')
ax1.set_title('Deterministic Process', fontsize=14)
ax1.set_xlabel('Time (years)')
ax1.set_ylabel('Price')
ax1.legend()
ax1.grid(True, alpha=0.3)

for i in range(n_paths):
    ax2.plot(t, S_stoch[:, i], linewidth=1, alpha=0.7)
ax2.plot(t, S_det, 'k--', linewidth=2, label='Deterministic')
ax2.set_title('Stochastic Process (GBM)', fontsize=14)
ax2.set_xlabel('Time (years)')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('deterministic_vs_stochastic.png', dpi=150)
plt.show()
```

### 2.2.2 随机游走（Random Walk）

#### 概念讲解

随机游走是最简单的随机过程，也是布朗运动的离散版本。

**简单随机游走**：
$$X_n = X_0 + \sum_{i=1}^{n} \xi_i$$

其中 $\xi_i$ 是独立同分布随机变量，通常取 $\pm 1$（对称随机游走）或 $\xi_i \sim N(\mu, \sigma^2)$。

**对数价格随机游走**（金融中最常用）：
$$\ln S_t = \ln S_0 + \sum_{i=1}^{t} r_i$$

其中 $r_i = \ln(S_i/S_{i-1})$ 是对数收益率。

**随机游走的性质**：
1. $E[X_n] = X_0 + n\mu$（线性增长）
2. $\text{Var}(X_n) = n\sigma^2$（线性增长）
3. 增量独立：$X_{n} - X_{n-1}$ 与 $X_{m} - X_{m-1}$ 独立（$n \neq m$）
4. 标度性：$\sqrt{n}$ 法则——标准差随 $\sqrt{n}$ 增长

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. 对称随机游走
# ============================================================

n_steps = 500
n_paths = 5

# 每步取 +1 或 -1，概率各 0.5
steps = np.random.choice([-1, 1], size=(n_steps, n_paths))
random_walk = np.cumsum(steps, axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
for i in range(n_paths):
    ax1.plot(random_walk[:, i], linewidth=1, alpha=0.7)
ax1.axhline(0, color='black', linewidth=0.5)
ax1.set_title('Symmetric Random Walk (+-1)', fontsize=14)
ax1.set_xlabel('Step')
ax1.grid(True, alpha=0.3)

# ============================================================
# 2. 带漂移的随机游走（对数价格）
# ============================================================

mu = 0.0005  # 日漂移
sigma = 0.02  # 日波动
steps_normal = np.random.normal(mu, sigma, (n_steps, n_paths))
log_price = np.cumsum(steps_normal, axis=0)

for i in range(n_paths):
    ax2.plot(np.exp(log_price[:, i]) * 100, linewidth=1, alpha=0.7)
ax2.set_title('Log-Price Random Walk (GBM)', fontsize=14)
ax2.set_xlabel('Trading Day')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('random_walk.png', dpi=150)
plt.show()

# ============================================================
# 3. 随机游走的标度性质
# ============================================================

print('随机游走的标度性质 (sqrt(n) 法则):')
for n in [10, 50, 100, 250, 500]:
    walks = np.cumsum(np.random.normal(0, 1, (n, 10000)), axis=0)
    theoretical_std = np.sqrt(n)
    empirical_std = walks[-1].std()
    print(f'  n={n:3d}: 理论std={theoretical_std:.2f}, 实际std={empirical_std:.2f}')
```

### 2.2.3 布朗运动（Brownian Motion / Wiener Process）

#### 概念讲解

布朗运动（也称维纳过程，Wiener Process）是连续时间随机过程的理论基石，是随机游走在连续时间极限下的结果。

**数学定义**：一个随机过程 $\{W(t)\}_{t \geq 0}$ 称为标准布朗运动（维纳过程），如果满足：

1. **$W(0) = 0$**（起点为零）
2. **独立增量**：对任意 $0 \leq t_1 < t_2 < t_3 < t_4$，增量 $W(t_2) - W(t_1)$ 与 $W(t_4) - W(t_3)$ 独立
3. **正态增量**：$W(t) - W(s) \sim N(0, t-s)$，即增量服从均值为0、方差为 $t-s$ 的正态分布
4. **连续路径**：$W(t)$ 的样本路径是连续的（但几乎处处不可微）

**布朗运动的关键性质**：

| 性质 | 数学表述 | 直观解释 |
|------|---------|---------|
| 均值为零 | $E[W(t)] = 0$ | 没有漂移方向 |
| 方差随时间线性增长 | $\text{Var}[W(t)] = t$ | $\sqrt{t}$ 标度 |
| 独立增量 | $W(t)-W(s) \perp W(s)$ | 未来与过去独立 |
| 连续但不可微 | 几乎处处不可微 | 路径无限"粗糙" |
| 自相似性 | $W(ct) \overset{d}{=} \sqrt{c} W(t)$ | 不同时间尺度统计相似 |

**连续性但不可微性**：
- 布朗运动的路径是连续的（没有跳跃）
- 但几乎处处不可微——在任何点上都没有确定的切线
- 这意味着 $\frac{dW}{dt}$ 不存在！这正是随机微积分与普通微积分的根本区别

**增量方差的推导**：

将时间 $[0, T]$ 分成 $n$ 等份，步长 $\Delta t = T/n$：
$$W(T) = \sum_{i=1}^{n} \Delta W_i, \quad \Delta W_i \sim N(0, \Delta t)$$

由于增量独立：
$$\text{Var}[W(T)] = \sum_{i=1}^{n} \text{Var}[\Delta W_i] = n \cdot \Delta t = T$$

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. 模拟布朗运动路径
# ============================================================

def simulate_brownian_motion(T, n_steps, n_paths, seed=None):
    """
    模拟标准布朗运动路径
    
    W(t) - W(s) ~ N(0, t-s)
    离散化: W(t_{i+1}) = W(t_i) + sqrt(dt) * Z_i
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_steps, n_paths))
    dW = np.sqrt(dt) * Z
    W = np.vstack([np.zeros((1, n_paths)), np.cumsum(dW, axis=0)])
    return W

T = 1.0
n_steps = 1000
n_paths = 10
W = simulate_brownian_motion(T, n_steps, n_paths, seed=42)
t = np.linspace(0, T, n_steps + 1)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 路径图
for i in range(n_paths):
    axes[0, 0].plot(t, W[:, i], linewidth=1, alpha=0.7)
axes[0, 0].set_title('Brownian Motion Paths', fontsize=14)
axes[0, 0].set_xlabel('Time')
axes[0, 0].set_ylabel('W(t)')
axes[0, 0].grid(True, alpha=0.3)

# 增量分布
dt = T / n_steps
dW = np.diff(W[:, 0])
axes[0, 1].hist(dW, bins=50, density=True, alpha=0.7, label='Empirical')
x = np.linspace(dW.min(), dW.max(), 100)
axes[0, 1].plot(x, stats.norm.pdf(x, 0, np.sqrt(dt)), 'r-', linewidth=2, label=f'N(0, {dt:.4f})')
axes[0, 1].set_title('Increment Distribution', fontsize=14)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 终点分布
axes[1, 0].hist(W[-1], bins=30, density=True, alpha=0.7, label=f'W({T}) empirical')
x = np.linspace(W[-1].min(), W[-1].max(), 100)
axes[1, 0].plot(x, stats.norm.pdf(x, 0, np.sqrt(T)), 'r-', linewidth=2, label=f'N(0, {T})')
axes[1, 0].set_title(f'Terminal Distribution W({T})', fontsize=14)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 方差随时间增长
checkpoints = [10, 50, 100, 250, 500, 1000]
variances = [W[cp].var() for cp in checkpoints]
theoretical_vars = [cp * T / n_steps for cp in checkpoints]
axes[1, 1].plot(checkpoints, variances, 'bo-', label='Empirical Var')
axes[1, 1].plot(checkpoints, theoretical_vars, 'r--', label='Theoretical Var = t')
axes[1, 1].set_title('Variance Growth: Var[W(t)] = t', fontsize=14)
axes[1, 1].set_xlabel('Time Step')
axes[1, 1].set_ylabel('Variance')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('brownian_motion.png', dpi=150)
plt.show()

# ============================================================
# 2. 验证布朗运动性质
# ============================================================

print('布朗运动性质验证:')
print(f'  E[W(T)] = {W[-1].mean():.6f} (理论: 0)')
print(f'  Var[W(T)] = {W[-1].var():.6f} (理论: {T})')
print(f'  Std[W(T)] = {W[-1].std():.6f} (理论: {np.sqrt(T):.6f})')

# 增量独立性检验
dW1 = W[100] - W[50]   # W(0.1) - W(0.05)
dW2 = W[200] - W[150]  # W(0.2) - W(0.15)
corr = np.corrcoef(dW1, dW2)[0, 1]
print(f'\n增量独立性检验:')
print(f'  Corr(W(0.1)-W(0.05), W(0.2)-W(0.15)) = {corr:.4f} (理论: 0)')
```

### 2.2.4 几何布朗运动（GBM）

#### 概念讲解

几何布朗运动（Geometric Brownian Motion, GBM）是Black-Scholes模型的基石，用于描述资产价格的动态变化。

**GBM的随机微分方程（SDE）**：

$$dS_t = \mu S_t dt + \sigma S_t dW_t$$

其中：
- $S_t$：时刻 $t$ 的资产价格
- $\mu$：漂移率（年化预期收益率）
- $\sigma$：波动率（年化收益率标准差）
- $W_t$：标准布朗运动
- $\mu S_t dt$：确定性漂移项（平均增长趋势）
- $\sigma S_t dW_t$：随机扩散项（不确定性）

**GBM的解析解推导**：

令 $X_t = \ln S_t$，由伊藤引理（将在2.3节详细讲解）：

$$dX_t = d(\ln S_t) = \left(\mu - \frac{\sigma^2}{2}\right) dt + \sigma dW_t$$

积分得到：
$$X_t = X_0 + \left(\mu - \frac{\sigma^2}{2}\right)t + \sigma W_t$$

因此：
$$S_t = S_0 \exp\left[\left(\mu - \frac{\sigma^2}{2}\right)t + \sigma W_t\right]$$

**关键性质**：
1. $\ln S_t \sim N\left(\ln S_0 + (\mu - \frac{\sigma^2}{2})t, \sigma^2 t\right)$
2. $S_t$ 服从对数正态分布
3. $E[S_t] = S_0 e^{\mu t}$（注意：没有 $-\sigma^2/2$ 修正项！）
4. $\text{Median}[S_t] = S_0 e^{(\mu - \sigma^2/2)t}$

**$-\sigma^2/2$ 修正项的直观理解**：
- 对数收益的均值是 $\mu - \sigma^2/2$（不是 $\mu$！）
- 这是因为 $E[e^X] = e^{E[X] + \text{Var}(X)/2}$（对数正态的性质）
- 为了使 $E[S_t] = S_0 e^{\mu t}$，对数收益的均值必须减去 $\sigma^2/2$
- 波动越大，对数收益的均值越低（"波动率拖累"效应）

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# ============================================================
# 1. GBM路径模拟
# ============================================================

def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=None):
    """
    模拟几何布朗运动路径
    
    SDE: dS = mu*S*dt + sigma*S*dW
    解析解: S(t) = S0 * exp((mu - sigma^2/2)*t + sigma*W(t))
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    # 方法1：使用解析解（精确）
    Z = rng.standard_normal((n_steps, n_paths))
    W = np.cumsum(np.sqrt(dt) * Z, axis=0)
    drift = (mu - 0.5 * sigma**2) * t[1:]
    log_S = np.log(S0) + drift[:, np.newaxis] + sigma * W
    S = np.vstack([S0 * np.ones((1, n_paths)), np.exp(log_S)])
    
    return t, S

# 参数
S0 = 100; mu = 0.08; sigma = 0.25; T = 1.0
n_steps = 252; n_paths = 100

t, S = simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=42)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 价格路径
for i in range(min(20, n_paths)):
    axes[0, 0].plot(t, S[:, i], linewidth=0.8, alpha=0.5)
axes[0, 0].plot(t, S0 * np.exp(mu * t), 'r--', linewidth=2, label='E[S(t)]=S0*exp(mu*t)')
axes[0, 0].set_title('GBM Price Paths', fontsize=14)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 对数价格
log_S = np.log(S)
for i in range(min(20, n_paths)):
    axes[0, 1].plot(t, log_S[:, i], linewidth=0.8, alpha=0.5)
drift_line = np.log(S0) + (mu - 0.5*sigma**2) * t
axes[0, 1].plot(t, drift_line, 'r--', linewidth=2, label='Drift')
axes[0, 1].set_title('Log-Price Paths (Arithmetic BM)', fontsize=14)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 终点分布
axes[1, 0].hist(S[-1], bins=30, density=True, alpha=0.7, label='Empirical')
x = np.linspace(S[-1].min(), S[-1].max(), 200)
# 对数正态PDF
log_mu = np.log(S0) + (mu - 0.5*sigma**2)*T
log_sigma = sigma * np.sqrt(T)
axes[1, 0].plot(x, stats.lognorm.pdf(x, s=log_sigma, scale=np.exp(log_mu)), 'r-', linewidth=2)
axes[1, 0].axvline(S0*np.exp(mu*T), color='green', linestyle='--', label='E[S(T)]')
axes[1, 0].set_title('Terminal Distribution S(T)', fontsize=14)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 对数收益率分布
log_returns = np.diff(np.log(S[:, 0]))
axes[1, 1].hist(log_returns, bins=50, density=True, alpha=0.7, label='Empirical')
x = np.linspace(log_returns.min(), log_returns.max(), 100)
dt = T / n_steps
axes[1, 1].plot(x, stats.norm.pdf(x, (mu-0.5*sigma**2)*dt, sigma*np.sqrt(dt)), 'r-', linewidth=2)
axes[1, 1].set_title('Log-Return Distribution', fontsize=14)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gbm_simulation.png', dpi=150)
plt.show()

# ============================================================
# 2. GBM性质验证
# ============================================================

print('GBM性质验证:')
print(f'  E[S(T)] = {S[-1].mean():.2f} (理论: {S0*np.exp(mu*T):.2f})')
print(f'  Median[S(T)] = {np.median(S[-1]):.2f} (理论: {S0*np.exp((mu-0.5*sigma**2)*T):.2f})')
print(f'  Std[S(T)] = {S[-1].std():.2f}')

# 不同波动率的影响
print(f'\n波动率对期望价格的影响 (sigma^2/2 修正):')
for sig in [0.1, 0.2, 0.3, 0.5]:
    _, S_sig = simulate_gbm(S0, mu, sig, T, 252, 10000, seed=42)
    print(f'  sigma={sig:.1f}: E[S(T)]={S_sig[-1].mean():.2f}, Median={np.median(S_sig[-1]):.2f}')
```

### 2.2.5 练习题与参考答案

#### 练习题

**练习2.4**：模拟1000条GBM路径（$S_0=100, \mu=0.10, \sigma=0.30, T=2$年），验证：
- (a) $E[S_T] = S_0 e^{\mu T}$
- (b) $\text{Median}[S_T] = S_0 e^{(\mu - \sigma^2/2)T}$
- (c) $\ln S_T$ 服从正态分布（JB检验）

**练习2.5**：证明布朗运动的增量独立性：计算 $\text{Corr}(W(t+s)-W(t), W(t)-W(0))$ 并验证其等于0。

#### 参考答案

```python
import numpy as np
from scipy import stats

# 练习2.4
np.random.seed(42)
S0, mu, sigma, T = 100, 0.10, 0.30, 2.0
n_paths = 10000
n_steps = 504
dt = T / n_steps
Z = np.random.standard_normal((n_steps, n_paths))
log_ST = np.log(S0) + (mu - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z.sum(axis=0)
ST = np.exp(log_ST)

print('练习2.4 GBM验证:')
print(f'  (a) E[S_T] = {ST.mean():.2f} (理论: {S0*np.exp(mu*T):.2f})')
print(f'  (b) Median[S_T] = {np.median(ST):.2f} (理论: {S0*np.exp((mu-0.5*sigma**2)*T):.2f})')
jb_stat, jb_pval = stats.jarque_bera(np.log(ST))
print(f'  (c) ln(S_T) JB检验: stat={jb_stat:.2f}, p={jb_pval:.4f}')
print(f'      正态性: {"通过" if jb_pval > 0.05 else "拒绝"}')

# 练习2.5
print('\n练习2.5 增量独立性:')
n_paths = 100000
n_steps = 1000
T = 1.0
dt = T / n_steps
Z = np.random.standard_normal((n_steps, n_paths))
W = np.vstack([np.zeros((1, n_paths)), np.cumsum(np.sqrt(dt)*Z, axis=0)])

for s in [0.1, 0.2, 0.5]:
    t = 0.5
    dW1 = W[int(t/dt)] - W[int(s/dt)]  # W(t) - W(s)
    dW2 = W[int(s/dt)] - W[0]            # W(s) - W(0)
    corr = np.corrcoef(dW1, dW2)[0, 1]
    print(f'  Corr(W({t})-W({s}), W({s})-W(0)) = {corr:.4f} (理论: 0)')
```
---

## 2.3 随机微积分

### 2.3.1 普通微积分 vs 随机微积分

#### 概念讲解

随机微积分（Stochastic Calculus，也称伊藤微积分）是处理含随机项的微分方程的数学工具。它与普通微积分有本质区别。

**核心区别**：

| 特征 | 普通微积分 | 随机微积分（伊藤微积分） |
|------|-----------|----------------------|
| 自变量 | 确定性变量 $t$ | 随机过程 $W(t)$ |
| 微分 $dx$ | $dx \to 0$ 时 $dx^2 \to 0$ | $dW^2 = dt$（不趋于0！） |
| 链式法则 | $df = f'(x)dx$ | $df = f'dx + \frac{1}{2}f''(dx)^2$ |
| 积分 | Riemann/Lebesgue | 伊藤积分 |
| 可微性 | 光滑函数可微 | 布朗运动处处不可微 |

**为什么 $dW^2 = dt$？**

这是随机微积分最反直觉但最重要的结果。推导如下：

将 $[0, T]$ 分成 $n$ 等份，$\Delta t = T/n$，则：

$$\sum_{i=1}^{n} (\Delta W_i)^2 = \sum_{i=1}^{n} (\sqrt{\Delta t} \cdot Z_i)^2 = \Delta t \sum_{i=1}^{n} Z_i^2$$

由于 $E[Z_i^2] = 1$，由大数定律：

$$\sum_{i=1}^{n} (\Delta W_i)^2 \xrightarrow{p} T \quad (n \to \infty)$$

即 $(dW)^2 = dt$（二次变分等于时间长度）。

**乘法规则表**：

| 乘积 | 结果 | 说明 |
|------|------|------|
| $dt \cdot dt$ | $0$ | 高阶无穷小 |
| $dt \cdot dW$ | $0$ | 高阶无穷小 |
| $dW \cdot dW$ | $dt$ | **核心规则** |
| $dW \cdot dt$ | $0$ | 高阶无穷小 |

### 2.3.2 伊藤引理（Itô's Lemma）

#### 概念讲解

伊藤引理是随机微积分的"链式法则"，是推导Black-Scholes方程的核心工具。

**定理（一维伊藤引理）**：

设 $X_t$ 满足随机微分方程：
$$dX_t = \mu(X_t, t) dt + \sigma(X_t, t) dW_t$$

若 $f(X_t, t)$ 是二次连续可微函数，则：

$$df = \left(\frac{\partial f}{\partial t} + \mu \frac{\partial f}{\partial x} + \frac{1}{2}\sigma^2 \frac{\partial^2 f}{\partial x^2}\right)dt + \sigma \frac{\partial f}{\partial x} dW_t$$

**与普通链式法则的对比**：
- 普通链式法则：$df = \frac{\partial f}{\partial t}dt + \frac{\partial f}{\partial x}dx$
- 修正项来源于 $dX^2$ 中的 $\sigma^2 dW^2 = \sigma^2 dt$

**推导过程（泰勒展开法）**：

对 $f(X, t)$ 做二阶泰勒展开：
$$df = \frac{\partial f}{\partial t}dt + \frac{\partial f}{\partial x}dX + \frac{1}{2}\frac{\partial^2 f}{\partial x^2}(dX)^2 + \frac{\partial^2 f}{\partial t \partial x}dt \cdot dX + \cdots$$

代入 $dX = \mu dt + \sigma dW$：
$$dX^2 = \mu^2 (dt)^2 + 2\mu\sigma \cdot dt \cdot dW + \sigma^2 (dW)^2 = \sigma^2 dt$$

（因为 $dt^2 \to 0$, $dt \cdot dW \to 0$, $dW^2 = dt$）

因此：
$$df = \left(\frac{\partial f}{\partial t} + \mu \frac{\partial f}{\partial x} + \frac{1}{2}\sigma^2 \frac{\partial^2 f}{\partial x^2}\right)dt + \sigma \frac{\partial f}{\partial x} dW_t$$

#### 应用示例：对数价格的SDE

设 $S_t$ 满足GBM：$dS = \mu S \cdot dt + \sigma S \cdot dW$

令 $f(S) = \ln S$，则：
- $\frac{\partial f}{\partial S} = \frac{1}{S}$
- $\frac{\partial^2 f}{\partial S^2} = -\frac{1}{S^2}$
- $\frac{\partial f}{\partial t} = 0$

代入伊藤引理：
$$d(\ln S) = \left(0 + \mu S \cdot \frac{1}{S} + \frac{1}{2}\sigma^2 S^2 \cdot \left(-\frac{1}{S^2}\right)\right)dt + \sigma S \cdot \frac{1}{S} dW$$

$$d(\ln S) = \left(\mu - \frac{\sigma^2}{2}\right)dt + \sigma dW$$

这就是GBM中对数收益率的SDE，$-\sigma^2/2$ 修正项来源于伊藤引理！

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. 伊藤引理数值验证：dW^2 = dt
# ============================================================

print('伊藤引理核心规则验证: dW^2 = dt')
print('=' * 50)

T = 1.0
for n_steps in [10, 100, 1000, 10000]:
    dt = T / n_steps
    n_paths = 10000
    Z = np.random.standard_normal((n_steps, n_paths))
    dW = np.sqrt(dt) * Z
    sum_dW2 = (dW**2).sum(axis=0)
    print(f'  n={n_steps:>5d}, dt={dt:.4f}:')
    print(f'    E[sum(dW^2)] = {sum_dW2.mean():.6f} (理论: T={T})')
    print(f'    Std[sum(dW^2)] = {sum_dW2.std():.6f} (趋近0)')

# ============================================================
# 2. 伊藤引理验证：对数价格
# ============================================================

print(f'\n伊藤引理验证: d(ln S) = (mu - sigma^2/2)dt + sigma*dW')
print('=' * 60)

S0, mu, sigma = 100, 0.10, 0.30
T = 1.0; n_steps = 252; n_paths = 10000
dt = T / n_steps

# 方法1：直接模拟S，再取对数
Z = np.random.standard_normal((n_steps, n_paths))
log_S_direct = np.log(S0) + np.cumsum((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z, axis=0)

# 方法2：模拟S，然后取对数
S = S0 * np.exp(np.cumsum((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z, axis=0))
log_S_from_S = np.log(S)

print(f'两种方法结果一致: {np.allclose(log_S_direct, log_S_from_S)}')
print(f'\n最终对数价格统计 (T={T}):')
print(f'  E[ln S_T] = {log_S_direct[-1].mean():.4f}'
print(f'  理论值 = ln(S0) + (mu-sigma^2/2)*T = {np.log(S0) + (mu-0.5*sigma**2)*T:.4f}')
print(f'  Var[ln S_T] = {log_S_direct[-1].var():.4f}'
print(f'  理论值 = sigma^2*T = {sigma**2*T:.4f}')

# ============================================================
# 3. 伊藤引理应用：f(S) = S^2
# ============================================================

print(f'\n伊藤引理应用: f(S) = S^2')
print('=' * 50)

# 由伊藤引理: d(S^2) = 2S*dS + (dS)^2 = 2S*(mu*S*dt + sigma*S*dW) + sigma^2*S^2*dt
# = (2*mu + sigma^2)*S^2*dt + 2*sigma*S^2*dW
print('d(S^2) = (2*mu + sigma^2)*S^2*dt + 2*sigma*S^2*dW')
print(f'\n验证: E[S_T^2] = S0^2 * exp((2*mu + sigma^2)*T)')
S2 = S[-1]**2
theory_S2 = S0**2 * np.exp((2*mu + sigma**2)*T)
print(f'  模拟: {S2.mean():.2f}')
print(f'  理论: {theory_S2:.2f}')
```

### 2.3.3 随机微分方程（SDE）

#### 概念讲解

**SDE的一般形式**：
$$dX_t = \mu(X_t, t)dt + \sigma(X_t, t)dW_t$$

其中 $\mu$ 是漂移系数（drift），$\sigma$ 是扩散系数（diffusion）。

**常见SDE及其解析解**：

| SDE | 名称 | 解析解 |
|-----|------|--------|
| $dX = \mu dt + \sigma dW$ | 算术BM | $X_t = X_0 + \mu t + \sigma W_t$ |
| $dS = \mu S dt + \sigma S dW$ | GBM | $S_t = S_0 e^{(\mu-\sigma^2/2)t + \sigma W_t}$ |
| $dX = \kappa(\theta - X)dt + \sigma dW$ | OU过程 | 有解析解（略） |
| $d\sigma = \kappa(\theta - \sigma)dt + \xi\sigma dW$ | CIR过程 | 无简单解析解 |

**数值解法：Euler-Maruyama方法**

Euler-Maruyama是最简单的SDE数值解法（类比于ODE的Euler方法）：

$$X_{n+1} = X_n + \mu(X_n, t_n)\Delta t + \sigma(X_n, t_n)\Delta W_n$$

其中 $\Delta W_n = \sqrt{\Delta t} \cdot Z_n$，$Z_n \sim N(0,1)$。

**Milstein方法**（更高精度）：

$$X_{n+1} = X_n + \mu\Delta t + \sigma\Delta W + \frac{1}{2}\sigma\sigma'[(\Delta W)^2 - \Delta t]$$

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================
# 1. Euler-Maruyama方法模拟GBM
# ============================================================

def euler_maruyama_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=None):
    """Euler-Maruyama方法模拟GBM"""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.zeros((n_steps + 1, n_paths))
    S[0] = S0
    for i in range(n_steps):
        dW = np.sqrt(dt) * rng.standard_normal(n_paths)
        S[i+1] = S[i] + mu * S[i] * dt + sigma * S[i] * dW
    return S

def analytical_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=None):
    """GBM解析解"""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_steps, n_paths))
    log_S = np.log(S0) + np.cumsum((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z, axis=0)
    return np.vstack([S0 * np.ones((1, n_paths)), np.exp(log_S)])

S0, mu, sigma, T = 100, 0.10, 0.30, 1.0
n_steps = 252; n_paths = 1000

S_em = euler_maruyama_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=42)
S_an = analytical_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=42)

print('Euler-Maruyama vs 解析解:')
print(f'  EM  E[S_T] = {S_em[-1].mean():.2f}')
print(f'  解析 E[S_T] = {S_an[-1].mean():.2f}')
print(f'  理论 E[S_T] = {S0*np.exp(mu*T):.2f}')
print(f'  EM  Std[S_T] = {S_em[-1].std():.2f}')
print(f'  解析 Std[S_T] = {S_an[-1].std():.2f}')

# ============================================================
# 2. Ornstein-Uhlenbeck过程
# ============================================================

def simulate_ou(theta, kappa, sigma_ou, X0, T, n_steps, n_paths, seed=None):
    """
    模拟Ornstein-Uhlenbeck过程
    dX = kappa*(theta - X)*dt + sigma_ou*dW
    
    解析解: X(t) = theta + (X0-theta)*exp(-kappa*t) + sigma*int_0^t exp(-kappa(t-s))dW(s)
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    X = np.zeros((n_steps + 1, n_paths))
    X[0] = X0
    for i in range(n_steps):
        dW = np.sqrt(dt) * rng.standard_normal(n_paths)
        X[i+1] = X[i] + kappa * (theta - X[i]) * dt + sigma_ou * dW
    return X

# 均值回归参数
theta = 0.05   # 长期均值（5%波动率）
kappa = 2.0    # 回归速度
sigma_ou = 0.1 # 扩散系数
X0 = 0.15      # 初始值（15%波动率）

X = simulate_ou(theta, kappa, sigma_ou, X0, 1.0, 252, 100, seed=42)
t = np.linspace(0, 1, 253)

fig, ax = plt.subplots(figsize=(12, 5))
for i in range(20):
    ax.plot(t, X[:, i], linewidth=0.8, alpha=0.5)
ax.axhline(theta, color='red', linestyle='--', linewidth=2, label=f'Long-run mean={theta}')
ax.set_title('Ornstein-Uhlenbeck Process (Mean Reverting)', fontsize=14)
ax.set_xlabel('Time (years)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ou_process.png', dpi=150)
plt.show()

print(f'\nOU过程统计:')
print(f'  长期均值 theta = {theta}')
print(f'  E[X(T)] = {X[-1].mean():.4f} (理论: {theta:.4f})')
print(f'  长期方差 = sigma^2/(2*kappa) = {sigma_ou**2/(2*kappa):.6f}')
print(f'  实际方差 = {X[-1].var():.6f}')
```

### 2.3.4 练习题与参考答案

#### 练习题

**练习2.6**：使用伊藤引理求 $f(S) = S^\alpha$（$\alpha > 0$）的微分，设 $dS = \mu S dt + \sigma S dW$。

**练习2.7**：用Euler-Maruyama方法模拟CIR过程 $dv = \kappa(\theta - v)dt + \xi\sqrt{v}dW$，参数 $\kappa=2, \theta=0.04, \xi=0.3, v_0=0.04$。

#### 参考答案

```python
import numpy as np

# 练习2.6: 伊藤引理求 d(S^alpha)
# f(S) = S^alpha
# f'(S) = alpha * S^(alpha-1)
# f''(S) = alpha*(alpha-1) * S^(alpha-2)
#
# d(S^alpha) = [mu*S*alpha*S^(alpha-1) + 0.5*sigma^2*S^2*alpha*(alpha-1)*S^(alpha-2)]dt + sigma*S*alpha*S^(alpha-1)dW
# = [alpha*mu*S^alpha + 0.5*alpha*(alpha-1)*sigma^2*S^alpha]dt + alpha*sigma*S^alpha*dW
# = alpha*S^alpha * [(mu + 0.5*(alpha-1)*sigma^2)dt + sigma*dW]
#
print('练习2.6: d(S^alpha) = alpha*S^alpha*[(mu+0.5*(alpha-1)*sigma^2)dt + sigma*dW]')
print('验证 (alpha=2): d(S^2) = S^2*[(2*mu+sigma^2)dt + 2*sigma*dW]')

# 练习2.7: CIR过程模拟
np.random.seed(42)
kappa, theta, xi, v0 = 2.0, 0.04, 0.3, 0.04
T, n_steps, n_paths = 1.0, 252, 1000
dt = T / n_steps
v = np.zeros((n_steps+1, n_paths))
v[0] = v0
for i in range(n_steps):
    dW = np.sqrt(dt) * np.random.standard_normal(n_paths)
    v[i+1] = v[i] + kappa*(theta - v[i])*dt + xi*np.sqrt(np.maximum(v[i], 0))*dW
    v[i+1] = np.maximum(v[i+1], 0)  # Feller条件不满足时截断

print(f'\n练习2.7 CIR过程模拟:')
print(f'  E[v(T)] = {v[-1].mean():.6f} (理论: {theta:.6f})')
print(f'  长期方差 = theta*xi^2/(2*kappa) = {theta*xi**2/(2*kappa):.6f}')
print(f'  实际方差 = {v[-1].var():.6f}')
print(f'  负值比例: {(v < 0).sum() / v.size * 100:.2f}%')
```

---

## 2.4 Black-Scholes模型

### 2.4.1 模型假设

#### 概念讲解

Black-Scholes模型（1973年）是期权定价理论的里程碑，由Fischer Black、Myron Scholes和Robert Merton提出。

**基本假设**：

1. **标的资产服从GBM**：$dS = \mu S dt + \sigma S dW$
2. **无风险利率恒定**：$r$ 为常数，可以无限制借贷
3. **无交易成本和税收**：连续交易，无摩擦
4. **无套利**：市场不存在无风险套利机会
5. **标的资产可卖空且无限制**
6. **期权为欧式**：只能在到期日行权
7. **无分红**：标的资产在期权存续期内不支付红利
8. **市场完全**：所有衍生品都可以用标的资产和无风险债券复制

### 2.4.2 BS PDE推导

#### 概念讲解

从伊藤引理出发推导Black-Scholes偏微分方程。

设期权价格为 $V(S, t)$，标的资产服从GBM：$dS = \mu S dt + \sigma S dW$

**第一步：对 $V(S,t)$ 应用伊藤引理**

$$dV = \left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt + \sigma S \frac{\partial V}{\partial S} dW$$

**第二步：构造无风险组合**

构造组合 $\Pi = V - \Delta S$，选择 $\Delta = \frac{\partial V}{\partial S}$（Delta对冲）

$$d\Pi = dV - \Delta \cdot dS$$

代入 $dV$ 和 $dS$：
$$d\Pi = \left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt + \sigma S \frac{\partial V}{\partial S} dW - \frac{\partial V}{\partial S}(\mu S dt + \sigma S dW)$$

消去 $dW$ 项（风险被对冲！）：
$$d\Pi = \left(\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right)dt$$

**第三步：无套利条件**

无风险组合的收益率必须等于无风险利率：
$$d\Pi = r\Pi dt = r\left(V - S\frac{\partial V}{\partial S}\right)dt$$

因此得到 **Black-Scholes PDE**：

$$\boxed{\frac{\partial V}{\partial t} + rS\frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} - rV = 0}$$

**关键洞察**：
- PDE中**不出现漂移率 $\mu$**！这意味着期权价格与投资者的风险偏好无关
- 这就是"风险中性定价"的基础
- 在风险中性测度下，$\mu$ 被 $r$ 替换

### 2.4.3 欧式期权解析解

#### 概念讲解

在风险中性测度下，BS PDE的边界条件为：
- 看涨期权：$C(S, T) = \max(S - K, 0)$
- 看跌期权：$P(S, T) = \max(K - S, 0)$

**欧式看涨期权公式**：

$$C = S_0 N(d_1) - K e^{-rT} N(d_2)$$

**欧式看跌期权公式**：

$$P = K e^{-rT} N(-d_2) - S_0 N(-d_1)$$

其中：

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}$$

$$d_2 = d_1 - \sigma\sqrt{T} = \frac{\ln(S_0/K) + (r - \sigma^2/2)T}{\sigma\sqrt{T}}$$

$N(\cdot)$ 为标准正态分布的累积分布函数。

**Put-Call Parity（看跌-看涨平价）**：

$$C - P = S_0 - K e^{-rT}$$

这个关系由无套利条件保证，不依赖任何模型假设。

**公式直观理解**：
- $S_0 N(d_1)$：标的资产的"期望价值"（风险中性下）
- $K e^{-rT} N(d_2)$：行权价的"期望贴现成本"
- $N(d_1)$：期权到期时处于实值的概率（近似）
- $N(d_2)$：行权被"执行"的概率（风险中性下）

```python
import numpy as np
from scipy.stats import norm

# ============================================================
# 1. Black-Scholes解析解
# ============================================================

def bs_call(S0, K, T, r, sigma):
    """Black-Scholes欧式看涨期权价格"""
    if T <= 0:
        return max(S0 - K, 0)
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

def bs_put(S0, K, T, r, sigma):
    """Black-Scholes欧式看跌期权价格"""
    if T <= 0:
        return max(K - S0, 0)
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return K * np.exp(-r*T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

def bs_call_put(S0, K, T, r, sigma):
    """同时计算看涨和看跌期权"""
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    call = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    put = K * np.exp(-r*T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return call, put, d1, d2

# 定价示例
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
call, put, d1, d2 = bs_call_put(S0, K, T, r, sigma)

print('Black-Scholes期权定价:')
print(f'  参数: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}')
print(f'  d1 = {d1:.4f}')
print(f'  d2 = {d2:.4f}')
print(f'  N(d1) = {norm.cdf(d1):.4f}')
print(f'  N(d2) = {norm.cdf(d2):.4f}')
print(f'  看涨期权 C = {call:.4f}')
print(f'  看跌期权 P = {put:.4f}')
print(f'  Put-Call Parity: C-P = {call-put:.4f}, S0-Ke^(-rT) = {S0-K*np.exp(-r*T):.4f}')
print(f'  检验: {np.isclose(call-put, S0-K*np.exp(-r*T))}')

# ============================================================
# 2. 期权价格随参数变化
# ============================================================

print(f'\n期权价格敏感性分析:')

# 随标的资产价格变化
S_range = np.linspace(70, 130, 13)
print('\n  随S0变化 (K=100):')
for s in S_range:
    c, p, _, _ = bs_call_put(s, 100, 1.0, 0.05, 0.20)
    print(f'    S0={s:5.1f}: Call={c:7.2f}, Put={p:7.2f}')

# 随波动率变化
sigma_range = np.linspace(0.05, 0.50, 10)
print('\n  随sigma变化 (S0=100, K=100):')
for sig in sigma_range:
    c, p, _, _ = bs_call_put(100, 100, 1.0, 0.05, sig)
    print(f'    sigma={sig:.2f}: Call={c:7.2f}, Put={p:7.2f}')

# 随到期时间变化
T_range = np.linspace(0.05, 2.0, 10)
print('\n  随T变化 (S0=100, K=100):')
for t in T_range:
    c, p, _, _ = bs_call_put(100, 100, t, 0.05, 0.20)
    print(f'    T={t:.2f}: Call={c:7.2f}, Put={p:7.2f}')

# ============================================================
# 3. 蒙特卡洛验证
# ============================================================

n_paths_list = [1000, 10000, 100000, 1000000]
print(f'\n蒙特卡洛验证BS价格:')
for n in n_paths_list:
    Z = np.random.standard_normal(n)
    ST = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    mc_call = np.exp(-r*T) * np.maximum(ST - K, 0).mean()
    mc_put = np.exp(-r*T) * np.maximum(K - ST, 0).mean()
    print(f'  n={n:>7d}: MC_Call={mc_call:.4f}, MC_Put={mc_put:.4f}')
print(f'  BS解析解: Call={call:.4f}, Put={put:.4f}')
```

### 2.4.4 希腊值（Greeks）

#### 概念讲解

希腊值（Greeks）衡量期权价格对各个参数的敏感度，是风险管理的关键工具。

**Delta ($\Delta$)**：期权价格对标的资产价格的敏感度

$$\Delta_C = \frac{\partial C}{\partial S} = N(d_1)$$
$$\Delta_P = \frac{\partial P}{\partial S} = N(d_1) - 1$$

- Delta对冲：持有 $\Delta$ 份标的资产来对冲期权风险
- 看涨期权 Delta $\in (0, 1)$，看跌期权 Delta $\in (-1, 0)$

**Gamma ($\Gamma$)**：Delta对标的资产价格的二阶敏感度

$$\Gamma = \frac{\partial^2 C}{\partial S^2} = \frac{\partial^2 P}{\partial S^2} = \frac{N'(d_1)}{S_0 \sigma \sqrt{T}}$$

- Gamma衡量Delta对冲的稳定性
- Gamma越大，需要越频繁地调整对冲

**Theta ($\Theta$)**：期权价格对时间的敏感度（时间衰减）

$$\Theta_C = -\frac{S_0 N'(d_1) \sigma}{2\sqrt{T}} - rK e^{-rT} N(d_2)$$
$$\Theta_P = -\frac{S_0 N'(d_1) \sigma}{2\sqrt{T}} + rK e^{-rT} N(-d_2)$$

- Theta通常为负（期权随时间流逝而贬值）
- "时间是期权买方的敌人，卖方的朋友"

**Vega ($\mathcal{V}$)**：期权价格对波动率的敏感度

$$\mathcal{V} = \frac{\partial C}{\partial \sigma} = \frac{\partial P}{\partial \sigma} = S_0 N'(d_1) \sqrt{T}$$

- Vega始终为正（波动率增加，期权价值增加）
- 注意：Vega不是希腊字母，但习惯上归为Greeks

**Rho ($\rho$)**：期权价格对无风险利率的敏感度

$$\rho_C = K T e^{-rT} N(d_2)$$
$$\rho_P = -K T e^{-rT} N(-d_2)$$

```python
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# ============================================================
# 1. Greeks计算函数
# ============================================================

def bs_greeks(S0, K, T, r, sigma):
    """计算所有Black-Scholes Greeks"""
    if T <= 1e-10:
        return {'delta_call': 1.0 if S0 > K else 0.0, 'delta_put': -1.0 if S0 > K else 0.0,
                'gamma': 0.0, 'theta_call': 0.0, 'theta_put': 0.0,
                'vega': 0.0, 'rho_call': 0.0, 'rho_put': 0.0}
    
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    nd1 = norm.pdf(d1)
    
    delta_call = norm.cdf(d1)
    delta_put = delta_call - 1
    gamma = nd1 / (S0 * sigma * np.sqrt(T))
    theta_call = (-S0 * nd1 * sigma / (2*np.sqrt(T))
                  - r * K * np.exp(-r*T) * norm.cdf(d2))
    theta_put = (-S0 * nd1 * sigma / (2*np.sqrt(T))
                 + r * K * np.exp(-r*T) * norm.cdf(-d2))
    vega = S0 * nd1 * np.sqrt(T)
    rho_call = K * T * np.exp(-r*T) * norm.cdf(d2)
    rho_put = -K * T * np.exp(-r*T) * norm.cdf(-d2)
    
    return {
        'delta_call': delta_call, 'delta_put': delta_put,
        'gamma': gamma, 'theta_call': theta_call/365, 'theta_put': theta_put/365,
        'vega': vega/100, 'rho_call': rho_call/100, 'rho_put': rho_put/100
    }

# 计算示例
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
greeks = bs_greeks(S0, K, T, r, sigma)

print('Black-Scholes Greeks:')
print(f'  参数: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}')
for name, value in greeks.items():
    print(f'  {name:15s}: {value:8.4f}')

# ============================================================
# 2. Greeks可视化
# ============================================================

S_range = np.linspace(70, 130, 200)
greeks_vs_S = {name: [] for name in greeks.keys()}
for s in S_range:
    g = bs_greeks(s, K, T, r, sigma)
    for name in greeks.keys():
        greeks_vs_S[name].append(g[name])

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
greek_names = ['delta_call', 'delta_put', 'gamma', 'theta_call', 'vega', 'rho_call']
titles = ['Delta (Call)', 'Delta (Put)', 'Gamma', 'Theta (Call, daily)', 'Vega (per 1%)', 'Rho (Call, per 1%)']
colors = ['blue', 'red', 'green', 'purple', 'orange', 'brown']

for idx, (name, title, color) in enumerate(zip(greek_names, titles, colors)):
    ax = axes[idx // 3, idx % 3]
    ax.plot(S_range, greeks_vs_S[name], color=color, linewidth=2)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('S0')
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.5)
    if name == 'delta_call':
        ax.axvline(K, color='gray', linestyle='--', alpha=0.5, label='K')
        ax.legend()

plt.tight_layout()
plt.savefig('greeks.png', dpi=150)
plt.show()

# ============================================================
# 3. Delta对冲模拟
# ============================================================

print(f'\nDelta对冲模拟:')
np.random.seed(42)
n_steps = 252
dt = 1.0 / n_steps
S_path = np.zeros(n_steps + 1)
S_path[0] = S0
for i in range(n_steps):
    S_path[i+1] = S_path[i] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*np.random.randn())

# 每日调整Delta对冲
hedge_pnl = 0
option_value = bs_call(S0, K, T, r, sigma)
delta_prev = bs_greeks(S0, K, T, r, sigma)['delta_call']
shares_held = delta_prev
cash = option_value - shares_held * S0

for i in range(n_steps):
    t_remaining = T - (i+1)*dt
    # 组合价值变化
    dS = S_path[i+1] - S_path[i]
    hedge_pnl += shares_held * dS
    # 重新计算Delta并调整
    if t_remaining > 1e-10:
        new_delta = bs_greeks(S_path[i+1], K, t_remaining, r, sigma)['delta_call']
        cash += (shares_held - new_delta) * S_path[i+1]
        shares_held = new_delta

final_option_payoff = max(S_path[-1] - K, 0)
final_hedge_value = cash + shares_held * S_path[-1]
print(f'  期权到期收益: {final_option_payoff:.2f}')
print(f'  对冲组合终值: {final_hedge_value:.2f}')
print(f'  对冲误差: {abs(final_hedge_value - final_option_payoff):.2f}')
```

### 2.4.5 练习题与参考答案

#### 练习题

**练习2.8**：计算以下期权的BS价格和所有Greeks：S0=120, K=110, T=0.5, r=0.03, sigma=0.25。

**练习2.9**：验证Put-Call Parity对多个行权价成立：$C - P = S_0 - Ke^{-rT}$。

**练习2.10**：用蒙特卡洛方法（100万路径）定价欧式看跌期权，并与BS解析解比较。

#### 参考答案

```python
import numpy as np
from scipy.stats import norm

# 练习2.8
S0, K, T, r, sigma = 120, 110, 0.5, 0.03, 0.25

def bs_call_put_greeks(S0, K, T, r, sigma):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    nd1 = norm.pdf(d1)
    call = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    put = K*np.exp(-r*T)*norm.cdf(-d2) - S0*norm.cdf(-d1)
    delta_c = norm.cdf(d1)
    delta_p = delta_c - 1
    gamma = nd1 / (S0*sigma*np.sqrt(T))
    vega = S0*nd1*np.sqrt(T) / 100
    theta_c = (-S0*nd1*sigma/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)) / 365
    theta_p = (-S0*nd1*sigma/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2)) / 365
    rho_c = K*T*np.exp(-r*T)*norm.cdf(d2) / 100
    rho_p = -K*T*np.exp(-r*T)*norm.cdf(-d2) / 100
    return call, put, delta_c, delta_p, gamma, theta_c, theta_p, vega, rho_c, rho_p

c, p, dc, dp, g, tc, tp, v, rc, rp = bs_call_put_greeks(S0, K, T, r, sigma)
print('练习2.8:')
print(f'  Call={c:.4f}, Put={p:.4f}')
print(f'  Delta_C={dc:.4f}, Delta_P={dp:.4f}')
print(f'  Gamma={g:.4f}')
print(f'  Theta_C={tc:.4f}, Theta_P={tp:.4f}')
print(f'  Vega={v:.4f}')
print(f'  Rho_C={rc:.4f}, Rho_P={rp:.4f}')

# 练习2.9
print('\n练习2.9: Put-Call Parity验证')
S0, T, r, sigma = 100, 1.0, 0.05, 0.20
for K in [80, 90, 100, 110, 120]:
    c, p, _, _, _, _, _, _, _, _ = bs_call_put_greeks(S0, K, T, r, sigma)
    lhs = c - p
    rhs = S0 - K*np.exp(-r*T)
    print(f'  K={K}: C-P={lhs:.4f}, S0-Ke^(-rT)={rhs:.4f}, 差={abs(lhs-rhs):.6f}')

# 练习2.10
print('\n练习2.10: 蒙特卡洛看跌期权定价')
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
n = 1000000
Z = np.random.standard_normal(n)
ST = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
mc_put = np.exp(-r*T) * np.maximum(K - ST, 0).mean()
bs_p = bs_call_put_greeks(S0, K, T, r, sigma)[1]
se = np.exp(-r*T) * np.maximum(K - ST, 0).std() / np.sqrt(n)
print(f'  MC Put = {mc_put:.4f} +/- {se:.4f}')
print(f'  BS Put = {bs_p:.4f}')
print(f'  差异 = {abs(mc_put - bs_p):.6f}')
```
---

## 2.5 二叉树模型

### 2.5.1 CRR模型

#### 概念讲解

二叉树模型（Binomial Tree Model）由Cox、Ross和Rubinstein（1979）提出，是期权定价的离散时间方法。它是Black-Scholes模型的离散近似，直观且灵活。

**CRR模型参数**：

将时间 $[0, T]$ 分成 $N$ 步，每步长 $\Delta t = T/N$。

在每个时间步，标的资产价格只能有两种变化：
- 上升：$S \to Su$，概率 $p$
- 下降：$S \to Sd$，概率 $1-p$

CRR参数选择：

$$u = e^{\sigma\sqrt{\Delta t}}, \quad d = e^{-\sigma\sqrt{\Delta t}} = \frac{1}{u}$$

$$p = \frac{e^{r\Delta t} - d}{u - d}$$

**风险中性定价原理**：

在风险中性测度下，期权的期望贴现值等于其无套利价格：
$$V_0 = e^{-rT} E^Q[\text{Payoff}]$$

在二叉树中，从到期日倒推计算每个节点的期权价值。

**与BS模型的关系**：
- 当 $N \to \infty$ 时，二叉树价格收敛到BS价格
- 二叉树可以处理美式期权（提前行权），BS公式不能

```python
import numpy as np
from scipy.stats import norm

# ============================================================
# 1. CRR二叉树参数
# ============================================================

def crr_parameters(S0, K, T, r, sigma, N):
    """
    计算CRR二叉树参数
    
    返回:
        dt: 时间步长
        u: 上升因子
        d: 下降因子
        p: 风险中性概率
        df: 贴现因子
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    return dt, u, d, p, df

# 示例参数
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
N = 4  # 4步二叉树
dt, u, d, p, df = crr_parameters(S0, K, T, r, sigma, N)

print('CRR二叉树参数 (N=4):')
print(f'  dt = {dt:.4f}')
print(f'  u = {u:.4f} (上升因子)')
print(f'  d = {d:.4f} (下降因子)')
print(f'  p = {p:.4f} (风险中性概率)')
print(f'  df = {df:.4f} (贴现因子)')

# 打印二叉树
print('\n二叉树价格路径 (4步):')
for step in range(N + 1):
    prices = [S0 * u**j * d**(step-j) for j in range(step+1)]
    indent = '  ' * step
    print(f'{indent}Step {step}: {[f"{p:.2f}" for p in prices]}')

# ============================================================
# 2. 欧式期权定价（递推法）
# ============================================================

def binomial_european_call(S0, K, T, r, sigma, N):
    """
    CRR二叉树定价欧式看涨期权
    
    方法：从到期日倒推
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    
    # 初始化到期日期权价值
    option_values = np.zeros(N + 1)
    for j in range(N + 1):
        ST = S0 * u**j * d**(N - j)
        option_values[j] = max(ST - K, 0)
    
    # 倒推
    for step in range(N - 1, -1, -1):
        for j in range(step + 1):
            option_values[j] = df * (p * option_values[j+1] + (1-p) * option_values[j])
    
    return option_values[0]

def binomial_european_put(S0, K, T, r, sigma, N):
    """CRR二叉树定价欧式看跌期权"""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    
    option_values = np.zeros(N + 1)
    for j in range(N + 1):
        ST = S0 * u**j * d**(N - j)
        option_values[j] = max(K - ST, 0)
    
    for step in range(N - 1, -1, -1):
        for j in range(step + 1):
            option_values[j] = df * (p * option_values[j+1] + (1-p) * option_values[j])
    
    return option_values[0]

# 定价
for N in [4, 10, 50, 100, 200, 500]:
    call = binomial_european_call(S0, K, T, r, sigma, N)
    put = binomial_european_put(S0, K, T, r, sigma, N)
    print(f'\nN={N:>3d}: Call={call:.4f}, Put={put:.4f}')

# BS解析解
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_call = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
bs_put = K * np.exp(-r*T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
print(f'\nBS解析解: Call={bs_call:.4f}, Put={bs_put:.4f}')

# ============================================================
# 3. 美式期权定价（提前行权）
# =============================================================

def binomial_american_put(S0, K, T, r, sigma, N):
    """
    CRR二叉树定价美式看跌期权
    
    关键区别：在每个节点检查是否提前行权
    V_node = max(内在价值, 持有价值)
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    
    # 初始化到期日
    option_values = np.zeros(N + 1)
    stock_prices = np.zeros(N + 1)
    for j in range(N + 1):
        stock_prices[j] = S0 * u**j * d**(N - j)
        option_values[j] = max(K - stock_prices[j], 0)
    
    # 倒推（每步检查提前行权）
    for step in range(N - 1, -1, -1):
        for j in range(step + 1):
            stock_prices[j] = S0 * u**j * d**(step - j)
            continuation = df * (p * option_values[j+1] + (1-p) * option_values[j])
            exercise = max(K - stock_prices[j], 0)
            option_values[j] = max(continuation, exercise)  # 关键！
    
    return option_values[0]

def binomial_american_call(S0, K, T, r, sigma, N):
    """CRR二叉树定价美式看涨期权（无分红时等价于欧式）"""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    
    option_values = np.zeros(N + 1)
    stock_prices = np.zeros(N + 1)
    for j in range(N + 1):
        stock_prices[j] = S0 * u**j * d**(N - j)
        option_values[j] = max(stock_prices[j] - K, 0)
    
    for step in range(N - 1, -1, -1):
        for j in range(step + 1):
            stock_prices[j] = S0 * u**j * d**(step - j)
            continuation = df * (p * option_values[j+1] + (1-p) * option_values[j])
            exercise = max(stock_prices[j] - K, 0)
            option_values[j] = max(continuation, exercise)
    
    return option_values[0]

print('\n美式 vs 欧式期权比较:')
print(f'参数: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}')
for N in [50, 100, 200, 500]:
    eur_call = binomial_european_call(S0, K, T, r, sigma, N)
    am_call = binomial_american_call(S0, K, T, r, sigma, N)
    eur_put = binomial_european_put(S0, K, T, r, sigma, N)
    am_put = binomial_american_put(S0, K, T, r, sigma, N)
    print(f'\nN={N}:')
    print(f'  Call: 欧式={eur_call:.4f}, 美式={am_call:.4f}, 差={am_call-eur_call:.4f}')
    print(f'  Put:  欧式={eur_put:.4f}, 美式={am_put:.4f}, 差={am_put-eur_put:.4f}')
print('\n注: 无分红时美式看涨=欧式看涨，美式看跌>欧式看跌')

# ============================================================
# 4. 收敛性分析
# ============================================================

print('\n二叉树收敛到BS价格:')
N_list = [10, 20, 50, 100, 200, 500, 1000]
print(f'{"N":>6s} {"Call":>10s} {"Error":>12s} {"Put":>10s} {"Error":>12s}')
for N in N_list:
    c = binomial_european_call(S0, K, T, r, sigma, N)
    p = binomial_european_put(S0, K, T, r, sigma, N)
    print(f'{N:>6d} {c:>10.4f} {c-bs_call:>12.6f} {p:>10.4f} {p-bs_put:>12.6f}')
```

### 2.5.2 练习题与参考答案

#### 练习题

**练习2.11**：用CRR二叉树（N=100）定价美式看跌期权，参数：S0=50, K=55, T=0.5, r=0.05, sigma=0.30。与欧式看跌期权比较。

**练习2.12**：分析二叉树步数N对定价精度的影响，绘制N vs 期权价格的收敛图。

#### 参考答案

```python
import numpy as np

# 练习2.11
S0, K, T, r, sigma = 50, 55, 0.5, 0.05, 0.30
N = 100

def binomial_european_put(S0, K, T, r, sigma, N):
    dt = T / N; u = np.exp(sigma*np.sqrt(dt)); d = np.exp(-sigma*np.sqrt(dt))
    p = (np.exp(r*dt) - d) / (u - d); df = np.exp(-r*dt)
    opt = np.zeros(N+1)
    for j in range(N+1): opt[j] = max(K - S0*u**j*d**(N-j), 0)
    for step in range(N-1, -1, -1):
        for j in range(step+1):
            opt[j] = df * (p*opt[j+1] + (1-p)*opt[j])
    return opt[0]

def binomial_american_put(S0, K, T, r, sigma, N):
    dt = T / N; u = np.exp(sigma*np.sqrt(dt)); d = np.exp(-sigma*np.sqrt(dt))
    p = (np.exp(r*dt) - d) / (u - d); df = np.exp(-r*dt)
    opt = np.zeros(N+1)
    for j in range(N+1): opt[j] = max(K - S0*u**j*d**(N-j), 0)
    for step in range(N-1, -1, -1):
        for j in range(step+1):
            S_j = S0*u**j*d**(step-j)
            cont = df * (p*opt[j+1] + (1-p)*opt[j])
            opt[j] = max(cont, max(K - S_j, 0))
    return opt[0]

eur_put = binomial_european_put(S0, K, T, r, sigma, N)
am_put = binomial_american_put(S0, K, T, r, sigma, N)
print(f'练习2.11:')
print(f'  欧式看跌: {eur_put:.4f}')
print(f'  美式看跌: {am_put:.4f}')
print(f'  提前行权溢价: {am_put - eur_put:.4f}')

# 练习2.12
print(f'\n练习2.12: 收敛性分析')
from scipy.stats import norm
d1 = (np.log(S0/K) + (r+0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_put_exact = K*np.exp(-r*T)*norm.cdf(-d2) - S0*norm.cdf(-d1)

N_list = [5, 10, 20, 50, 100, 200, 500]
for N in N_list:
    p = binomial_european_put(S0, K, T, r, sigma, N)
    print(f'  N={N:>4d}: Put={p:.4f}, Error={p-bs_put_exact:.6f}')
```

---

## 2.6 隐含波动率

### 2.6.1 定义与意义

#### 概念讲解

**隐含波动率（Implied Volatility, IV）**：将市场期权价格代入BS公式，反解出的波动率参数。

数学定义：给定市场期权价格 $C_{\text{market}}$，隐含波动率 $\sigma_{\text{impl}}$ 满足：

$$C_{\text{market}} = C_{\text{BS}}(S_0, K, T, r, \sigma_{\text{impl}})$$

**隐含波动率的意义**：
1. **市场预期**：反映市场对未来实际波动率的预期
2. **定价基准**：作为新期权定价的输入参数
3. **相对价值**：比较不同期权的"便宜"或"昂贵"
4. **风险指标**：高IV通常意味着高不确定性/风险

### 2.6.2 牛顿法求解隐含波动率

#### 概念讲解

求解隐含波动率等价于求方程的根：
$$f(\sigma) = C_{\text{BS}}(\sigma) - C_{\text{market}} = 0$$

**牛顿法迭代公式**：

$$\sigma_{n+1} = \sigma_n - \frac{f(\sigma_n)}{f'(\sigma_n)} = \sigma_n - \frac{C_{\text{BS}}(\sigma_n) - C_{\text{market}}}{\mathcal{V}(\sigma_n)}$$

其中 $\mathcal{V} = \frac{\partial C}{\partial \sigma}$ 是Vega。

**牛顿法的优点**：二次收敛（收敛速度快）
**牛顿法的缺点**：需要计算Vega（导数），初始值选择不当可能不收敛

```python
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

# ============================================================
# 1. BS价格和Vega函数
# ============================================================

def bs_call_price(S0, K, T, r, sigma):
    if T <= 1e-10:
        return max(S0 - K, 0)
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

def bs_vega(S0, K, T, r, sigma):
    if T <= 1e-10:
        return 0.0
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return S0 * norm.pdf(d1) * np.sqrt(T)

# ============================================================
# 2. 牛顿法求隐含波动率
# ============================================================

def implied_vol_newton(S0, K, T, r, market_price, option_type='call',
                         sigma0=0.2, max_iter=100, tol=1e-8):
    """
    牛顿法求解隐含波动率
    
    参数:
        S0: 标的资产价格
        K: 行权价格
        T: 到期时间（年）
        r: 无风险利率
        market_price: 市场期权价格
        option_type: 'call' 或 'put'
        sigma0: 初始猜测
        max_iter: 最大迭代次数
        tol: 收敛容差
    
    返回:
        sigma_impl: 隐含波动率
    """
    sigma = sigma0
    for i in range(max_iter):
        if option_type == 'call':
            price = bs_call_price(S0, K, T, r, sigma)
        else:
            # 使用put-call parity转换
            call_price = bs_call_price(S0, K, T, r, sigma)
            price = call_price - S0 + K * np.exp(-r*T)
        
        diff = price - market_price
        vega = bs_vega(S0, K, T, r, sigma)
        
        if abs(vega) < 1e-12:
            break
        
        sigma_new = sigma - diff / vega
        sigma_new = max(sigma_new, 1e-6)  # 防止负波动率
        
        if abs(sigma_new - sigma) < tol:
            return sigma_new
        sigma = sigma_new
    
    return sigma

# ============================================================
# 3. Brent方法（更稳健）
# ============================================================

def implied_vol_brent(S0, K, T, r, market_price, option_type='call'):
    """Brent方法求解隐含波动率（不依赖导数，更稳健）"""
    def objective(sigma):
        if option_type == 'call':
            return bs_call_price(S0, K, T, r, sigma) - market_price
        else:
            call = bs_call_price(S0, K, T, r, sigma)
            put = call - S0 + K * np.exp(-r*T)
            return put - market_price
    
    return brentq(objective, 1e-6, 5.0)

# ============================================================
# 4. 计算示例
# ============================================================

S0, K, T, r, sigma_true = 100, 100, 1.0, 0.05, 0.25
market_call = bs_call_price(S0, K, T, r, sigma_true)

print('隐含波动率求解:')
print(f'  真实波动率: {sigma_true:.4f}')
print(f'  市场看涨价格: {market_call:.4f}')

# 牛顿法
iv_newton = implied_vol_newton(S0, K, T, r, market_call, 'call')
print(f'  牛顿法 IV: {iv_newton:.6f} (误差: {abs(iv_newton-sigma_true):.2e})')

# Brent方法
iv_brent = implied_vol_brent(S0, K, T, r, market_call, 'call')
print(f'  Brent法 IV: {iv_brent:.6f} (误差: {abs(iv_brent-sigma_true):.2e})')

# ============================================================
# 5. 波动率微笑与偏斜
# ============================================================

print('\n波动率微笑 (Volatility Smile/Skew):')
print('不同行权价的隐含波动率:')

strikes = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120])

# 模拟市场波动率微笑（典型偏斜：低行权价IV高）
smile_curve = 0.20 + 0.0003 * (strikes - 100)**2 - 0.001 * (strikes - 100)

ivs = []
for K_i in strikes:
    mkt_price = bs_call_price(S0, K_i, T, r, smile_curve[strikes == K_i][0])
    iv = implied_vol_newton(S0, K_i, T, r, mkt_price, 'call')
    ivs.append(iv)
    print(f'  K={K_i:>3d}: Market Price={mkt_price:>7.2f}, IV={iv:.4f}')

print(f'\n波动率微笑形状:')
print(f'  ATM IV (K=100): {ivs[4]:.4f}')
print(f'  OTM Put IV (K=80): {ivs[0]:.4f}')
print(f'  OTM Call IV (K=120): {ivs[-1]:.4f}')

# ============================================================
# 6. 波动率曲面
# ============================================================

print('\n波动率曲面 (Volatility Surface):')
print('不同到期时间和行权价的隐含波动率矩阵')

maturities = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
strike_grid = np.array([85, 90, 95, 100, 105, 110, 115])

print(f'\n{"K\\T":>6s}', end='')
for T_i in maturities:
    print(f' {"T="+str(T_i):>8s}', end='')
print()

for K_i in strike_grid:
    print(f'{K_i:>6d}', end='')
    for T_i in maturities:
        # 模拟波动率曲面
        moneyness = np.log(K_i / S0)
        iv_surface = 0.20 + 0.001 * (T_i - 1)**2 - 0.15 * moneyness + 0.05 * moneyness**2
        iv_surface = max(iv_surface, 0.05)
        mkt = bs_call_price(S0, K_i, T_i, r, iv_surface)
        iv = implied_vol_newton(S0, K_i, T_i, r, mkt, 'call')
        print(f' {iv:>8.4f}', end='')
    print()
```

### 2.6.3 练习题与参考答案

#### 练习题

**练习2.13**：给定市场看跌期权价格=5.50，参数S0=100, K=100, T=0.5, r=0.03，用牛顿法和Brent法分别求隐含波动率。

**练习2.14**：构建一个波动率微笑：对行权价K=80,85,...,120，用BS公式生成市场价（假设真实sigma=0.25），然后反求IV，验证是否能恢复原始波动率。

#### 参考答案

```python
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def bs_call(S0, K, T, r, sigma):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_vega(S0, K, T, r, sigma):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return S0*norm.pdf(d1)*np.sqrt(T)

# 练习2.13
S0, K, T, r, market_put = 100, 100, 0.5, 0.03, 5.50

# 牛顿法
sigma = 0.2  # 初始猜测
for i in range(100):
    call = bs_call(S0, K, T, r, sigma)
    put = call - S0 + K*np.exp(-r*T)
    diff = put - market_put
    vega = bs_vega(S0, K, T, r, sigma)
    if abs(vega) < 1e-12: break
    sigma_new = sigma - diff / vega
    if abs(sigma_new - sigma) < 1e-8: break
    sigma = max(sigma_new, 1e-6)
iv_newton = sigma

# Brent法
def obj(sig):
    c = bs_call(S0, K, T, r, sig)
    p = c - S0 + K*np.exp(-r*T)
    return p - market_put
iv_brent = brentq(obj, 1e-6, 5.0)

print(f'练习2.13:')
print(f'  牛顿法 IV: {iv_newton:.6f}')
print(f'  Brent法 IV: {iv_brent:.6f}')
print(f'  差异: {abs(iv_newton - iv_brent):.2e}')

# 练习2.14
print(f'\n练习2.14: 波动率微笑验证')
S0, T, r, sigma_true = 100, 1.0, 0.05, 0.25
strikes = range(80, 125, 5)
print(f'{"K":>4s} {"BS Price":>10s} {"IV (Newton)":>12s} {"Error":>12s}')
for K_i in strikes:
    mkt = bs_call(S0, K_i, T, r, sigma_true)
    # 牛顿法反求
    sig = 0.2
    for _ in range(100):
        c = bs_call(S0, K_i, T, r, sig)
        v = bs_vega(S0, K_i, T, r, sig)
        if abs(v) < 1e-12: break
        sig_new = sig - (c - mkt) / v
        if abs(sig_new - sig) < 1e-10: break
        sig = max(sig_new, 1e-8)
    print(f'{K_i:>4d} {mkt:>10.4f} {sig:>12.6f} {abs(sig-sigma_true):>12.2e}')
```

---

## 附录：Python量化金融速查表

```python
# ============================================================
# NumPy速查
# ============================================================
import numpy as np
np.array([1, 2, 3])             # 创建数组
np.zeros((3, 4))                 # 全零数组
np.ones((2, 3))                  # 全一数组
np.eye(4)                        # 单位矩阵
np.arange(0, 10, 1)              # 等差数列
np.linspace(0, 1, 100)          # 等间距
np.random.seed(42)               # 设置随机种子
rng = np.random.default_rng(42) # 新版随机数生成器
rng.standard_normal(100)         # 标准正态
rng.normal(0, 1, 100)           # 正态分布
rng.multivariate_normal(mu, cov) # 多元正态
np.linalg.inv(A)                 # 矩阵求逆
np.linalg.eigh(A)               # 对称矩阵特征值分解
np.linalg.svd(A)                 # SVD
np.linalg.solve(A, b)           # 解线性方程组
np.linalg.lstsq(X, y)           # 最小二乘
np.linalg.cholesky(C)            # Cholesky分解

# ============================================================
# Pandas速查
# ============================================================
import pandas as pd
pd.DataFrame(data)               # 创建DataFrame
pd.Series(data)                  # 创建Series
pd.date_range(start, periods, freq='B')  # 日期范围
df.pct_change()                  # 百分比变化
df.shift(1)                      # 平移
df.rolling(20).mean()           # 滚动均值
df.ewm(span=20).mean()          # 指数加权均值
df.resample('W').last()         # 周重采样
df.groupby('col').agg(...)       # 分组聚合
pd.merge(df1, df2, on='key')     # 合并
pd.concat([df1, df2])            # 拼接
df.fillna(method='ffill')        # 前向填充
df.dropna()                      # 删除缺失值

# ============================================================
# SciPy速查
# ============================================================
from scipy.stats import norm
norm.pdf(x, mu, sigma)          # PDF
norm.cdf(x, mu, sigma)          # CDF
norm.ppf(q, mu, sigma)          # 分位数
norm.ppf(0.05)                  # 5%分位数
norm.rvs(size=100)              # 随机数
norm.fit(data)                  # MLE拟合
stats.jarque_bera(data)         # JB正态性检验
stats.shapiro(data)              # SW正态性检验
from scipy.optimize import brentq, minimize
brentq(f, a, b)                 # 求根
minimize(f, x0)                 # 优化

# ============================================================
# Black-Scholes速查
# ============================================================
def bs_call(S, K, T, r, sig):
    d1 = (np.log(S/K) + (r+0.5*sig**2)*T) / (sig*np.sqrt(T))
    d2 = d1 - sig*np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_put(S, K, T, r, sig):
    d1 = (np.log(S/K) + (r+0.5*sig**2)*T) / (sig*np.sqrt(T))
    d2 = d1 - sig*np.sqrt(T)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
```