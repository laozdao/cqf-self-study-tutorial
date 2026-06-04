# CQF自学教程：Module 3 — 有限差分法与偏微分方程

> **Certificate in Quantitative Finance (CQF) 自学系列教程**
> 本模块系统讲解偏微分方程（PDE）在金融衍生品定价中的应用，以及有限差分法（FDM）的数值求解技术。从Black-Scholes方程的推导出发，逐步深入显式、隐式、Crank-Nicolson三种有限差分格式，最终实现美式期权的自由边界问题求解。

---

## 目录

- [3.1 偏微分方程基础](#31-偏微分方程基础)
- [3.2 有限差分法基础](#32-有限差分法基础)
- [3.3 显式有限差分法（Explicit FDM）](#33-显式有限差分法explicit-fdm)
- [3.4 隐式有限差分法（Implicit FDM）](#34-隐式有限差分法implicit-fdm)
- [3.5 Crank-Nicolson方法](#35-crank-nicolson方法)
- [3.6 三种方法对比](#36-三种方法对比)
- [3.7 自由边界问题](#37-自由边界问题)

---

## 3.1 偏微分方程基础

### 3.1.1 什么是PDE

**偏微分方程（Partial Differential Equation, PDE）** 是包含未知多元函数及其偏导数的方程。与常微分方程（ODE）只涉及一个自变量不同，PDE涉及两个或更多自变量。

**一般形式：**

$$F\left(x_1, x_2, \ldots, x_n, u, \frac{\partial u}{\partial x_1}, \ldots, \frac{\partial u}{\partial x_n}, \frac{\partial^2 u}{\partial x_1^2}, \ldots\right) = 0$$

其中 $u = u(x_1, x_2, \ldots, x_n)$ 是未知函数。

**按阶数分类：**
- **一阶PDE**：最高阶偏导数为一阶，例如 $\frac{\partial u}{\partial t} + c\frac{\partial u}{\partial x} = 0$（传输方程）
- **二阶PDE**：最高阶偏导数为二阶，例如 $\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = 0$（Laplace方程）

**二阶线性PDE的分类：**

对于一般二阶线性PDE：

$$A\frac{\partial^2 u}{\partial x^2} + B\frac{\partial^2 u}{\partial x \partial y} + C\frac{\partial^2 u}{\partial y^2} + D\frac{\partial u}{\partial x} + E\frac{\partial u}{\partial y} + Fu = G$$

根据判别式 $\Delta = B^2 - 4AC$ 的符号：

| 类型 | 条件 | 典型代表 |
|------|------|----------|
| 椭圆型 | $B^2 - 4AC < 0$ | Laplace方程 |
| 抛物型 | $B^2 - 4AC = 0$ | 热方程（扩散方程） |
| 双曲型 | $B^2 - 4AC > 0$ | 波动方程 |

**直观理解：**
- **椭圆型**描述稳态问题（如温度平衡分布）
- **抛物型**描述随时间演化的扩散过程（如热传导、期权定价）
- **双曲型**描述波的传播过程（如声波、电磁波）

金融中最重要的PDE——Black-Scholes方程——属于**抛物型**，因为它描述的是期权价值随时间和标的资产价格变化的演化过程。

### 3.1.2 金融中的PDE

#### 热方程（Heat Equation）

热方程是最基本的抛物型PDE，描述热量在空间中的扩散过程：

$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}$$

其中：
- $u(x, t)$ 是位置 $x$ 在时间 $t$ 的温度
- $\alpha > 0$ 是热扩散系数

**物理意义：** 温度的变化率正比于温度分布的"弯曲程度"（二阶空间导数）。如果某点的温度高于周围（二阶导数为负），该点温度将下降；反之则上升。

**基本解（Fundamental Solution）：**

初始条件 $u(x, 0) = \delta(x)$（点热源）的解为：

$$u(x, t) = \frac{1}{\sqrt{4\pi\alpha t}} \exp\left(-\frac{x^2}{4\alpha t}\right)$$

这是一个以原点为中心、方差为 $2\alpha t$ 的高斯分布。随着时间推移，热量向两侧扩散，峰值降低但总量守恒。

#### Black-Scholes方程

Black-Scholes偏微分方程是金融工程中最核心的PDE，描述欧式期权价格 $V(S, t)$ 随标的资产价格 $S$ 和时间 $t$ 的变化：

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0$$

其中：
- $V(S, t)$：期权价格
- $\sigma$：标的资产波动率（volatility）
- $r$：无风险利率（risk-free rate）
- $S$：标的资产当前价格
- $t$：当前时间（距到期还有 $\tau = T - t$）

**与热方程的关系：** 通过变量替换，BS方程可以转化为标准热方程。这是有限差分法求解BS方程的理论基础。

**变量替换过程：**

令 $S = Ke^x$，$\tau = \frac{1}{2}\sigma^2(T-t)$，$V(S, t) = Kv(x, \tau)$，其中 $K$ 为执行价格。则BS方程变为：

$$\frac{\partial v}{\partial \tau} = \frac{\partial^2 v}{\partial x^2} + (k-1)\frac{\partial v}{\partial x} - kv$$

其中 $k = \frac{2r}{\sigma^2}$。

进一步令 $v = e^{\alpha x + \beta \tau} u(x, \tau)$，选择适当的 $\alpha$ 和 $\beta$，可以消去一阶导数项和零阶项，得到标准热方程 $\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial x^2}$。

### 3.1.3 边界条件与终值条件

PDE的完整定解问题需要：
1. **PDE本身**（描述内部演化规律）
2. **初始/终值条件**（给出某一时刻的状态）
3. **边界条件**（给出空间边界上的行为）

#### 终值条件（Terminal Condition）

对于期权定价问题，我们知道到期时刻 $t = T$ 期权的确切价值——即**到期收益函数（Payoff）**：

**欧式看涨期权：**
$$V(S, T) = \max(S - K, 0) = (S - K)^+$$

**欧式看跌期权：**
$$V(S, T) = \max(K - S, 0) = (K - S)^+$$

**注意：** 在金融中，我们通常进行时间反向变换 $\tau = T - t$，将终值条件转化为初始条件：

$$V(S, \tau=0) = \text{Payoff}(S)$$

#### 边界条件（Boundary Conditions）

**对于欧式看涨期权：**

当 $S \to 0$ 时：$V(0, t) = 0$（标的资产价格为零，看涨期权永远没有价值）

当 $S \to \infty$ 时：$V(S, t) \approx S - Ke^{-r(T-t)}$（期权几乎确定会被行权）

**对于欧式看跌期权：**

当 $S \to 0$ 时：$V(0, t) = Ke^{-r(T-t)}$

当 $S \to \infty$ 时：$V(S, t) = 0$

**边界条件的类型：**

| 类型 | 数学表达 | 金融含义 |
|------|----------|----------|
| Dirichlet | $u(a, t) = g(t)$ | 直接给定边界值 |
| Neumann | $\frac{\partial u}{\partial x}\bigg|_{x=a} = h(t)$ | 给定边界导数（如Delta对冲） |
| Robin（混合） | $\alpha u + \beta\frac{\partial u}{\partial x} = g(t)$ | 线性组合 |
| 周期性 | $u(a, t) = u(b, t)$ | 周期边界 |

#### 完整定解问题示例

欧式看涨期权的完整BS定解问题：

$$
\begin{cases}
\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0, & 0 < S < S_{\max}, \quad 0 < t < T \\[6pt]
V(S, T) = \max(S - K, 0), & \text{终值条件} \\[6pt]
V(0, t) = 0, & \text{左边界（Dirichlet）} \\[6pt]
V(S_{\max}, t) = S_{\max} - Ke^{-r(T-t)}, & \text{右边界（Dirichlet）}
\end{cases}
$$

### 3.1.4 从随机过程到PDE的推导（Feynman-Kac定理）

这是理解金融PDE最核心的理论桥梁：**为什么期权价格满足PDE？**

#### 伊藤引理回顾

设 $S(t)$ 服从几何布朗运动（GBM）：

$$dS = \mu S \, dt + \sigma S \, dW_t$$

其中 $W_t$ 是标准布朗运动。

设 $V(S, t)$ 是 $S$ 和 $t$ 的二次可微函数，由**伊藤引理（Ito's Lemma）**：

$$dV = \frac{\partial V}{\partial t} dt + \frac{\partial V}{\partial S} dS + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} dt$$

将 $dS$ 代入：

$$dV = \left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right) dt + \sigma S \frac{\partial V}{\partial S} dW_t$$

#### Delta对冲推导BS方程

**步骤1：构造对冲组合**

持有 $\Delta = \frac{\partial V}{\partial S}$ 份标的资产的多头，同时卖出1份期权。组合价值：

$$\Pi = -V + \frac{\partial V}{\partial S} \cdot S$$

**步骤2：计算组合的瞬时变化**

$$d\Pi = -dV + \frac{\partial V}{\partial S} \cdot dS$$

将伊藤引理展开的 $dV$ 代入：

$$d\Pi = -\left(\frac{\partial V}{\partial t} + \mu S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right) dt - \sigma S \frac{\partial V}{\partial S} dW_t + \frac{\partial V}{\partial S}(\mu S \, dt + \sigma S \, dW_t)$$

**关键观察：** $dW_t$ 项恰好抵消！

$$d\Pi = -\left(\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2}\right) dt$$

**步骤3：无套利条件**

组合 $\Pi$ 是无风险的（$dW_t$ 项为零），因此其收益率必须等于无风险利率：

$$d\Pi = r\Pi \, dt = r\left(-V + \frac{\partial V}{\partial S} S\right) dt$$

**步骤4：整理得到BS方程**

$$\boxed{\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0}$$

**重要结论：**
1. 漂移率 $\mu$ 在推导过程中被消去了！这意味着期权价格不依赖于标的资产的预期收益率。
2. 这就是**风险中性定价**的数学基础。
3. PDE中只出现 $r$ 和 $\sigma$，不出现 $\mu$。

#### Feynman-Kac定理

**Feynman-Kac定理**是连接PDE与随机过程（期望）的桥梁，是蒙特卡洛方法的理论基础。

**定理（Feynman-Kac）：**

设 $X_t$ 服从随机微分方程：

$$dX_t = \mu(X_t, t) dt + \sigma(X_t, t) dW_t$$

定义：

$$f(x, t) = \mathbb{E}\left[e^{-\int_t^T r(X_s, s) ds} \cdot g(X_T) \bigg| X_t = x\right]$$

则 $f(x, t)$ 满足PDE：

$$\frac{\partial f}{\partial t} + \mu(x, t)\frac{\partial f}{\partial x} + \frac{1}{2}\sigma^2(x, t)\frac{\partial^2 f}{\partial x^2} - r(x, t) f = 0$$

终值条件：$f(x, T) = g(x)$

**金融意义：** 期权价格既可以表示为PDE的解，也可以表示为风险中性测度下到期收益的期望值的贴现。这就是**PDE方法**和**蒙特卡洛方法**等价的理论基础。

#### Python验证：随机过程与PDE解的一致性

```python
"""
验证Feynman-Kac定理：通过蒙特卡洛模拟验证期权价格
同时满足BS-PDE和期望表示
"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# ==================== 参数设置 ====================
S0 = 100       # 标的资产初始价格
K = 100        # 执行价格
T = 1.0        # 到期时间（年）
r = 0.05       # 无风险利率
sigma = 0.2    # 波动率
N_sim = 100000 # 蒙特卡洛模拟路径数

# ==================== Black-Scholes解析解 ====================
def bs_call_price(S, K, T, r, sigma):
    """Black-Scholes欧式看涨期权解析解"""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

# ==================== 蒙特卡洛方法（Feynman-Kac期望表示）====================
def mc_call_price(S0, K, T, r, sigma, N_sim):
    """
    蒙特卡洛方法定价欧式看涨期权
    基于Feynman-Kac定理：C = e^{-rT} E^Q[max(S_T - K, 0)]
    """
    Z = np.random.standard_normal(N_sim)
    # 风险中性测度下：S_T = S0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(S_T - K, 0)
    call_price = np.exp(-r*T) * np.mean(payoffs)
    std_error = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_sim)
    return call_price, std_error

# ==================== 验证 ====================
bs_price = bs_call_price(S0, K, T, r, sigma)
mc_price, mc_se = mc_call_price(S0, K, T, r, sigma, N_sim)

print("=" * 60)
print("Feynman-Kac定理验证：PDE解 vs 蒙特卡洛期望")
print("=" * 60)
print(f"Black-Scholes解析解（PDE解）: {bs_price:.6f}")
print(f"蒙特卡洛估计（期望表示）:     {mc_price:.6f}")
print(f"蒙特卡洛标准误差:             {mc_se:.6f}")
print(f"差异:                          {abs(bs_price - mc_price):.6f}")
print(f"差异/标准误差:                 {abs(bs_price - mc_price)/mc_se:.2f} 倍")

# ==================== 可视化 ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

S_range = np.linspace(50, 150, 20)
bs_prices = [bs_call_price(S, K, T, r, sigma) for S in S_range]
mc_prices = [mc_call_price(S, K, T, r, sigma, N_sim)[0] for S in S_range]

axes[0].plot(S_range, bs_prices, 'b-', linewidth=2, label='BS解析解（PDE）')
axes[0].plot(S_range, mc_prices, 'ro--', markersize=4, label='蒙特卡洛（期望）')
axes[0].set_xlabel('标的资产价格 S', fontsize=12)
axes[0].set_ylabel('看涨期权价格', fontsize=12)
axes[0].set_title('Feynman-Kac定理验证', fontsize=13)
axes[0].legend(fontsize=11); axes[0].grid(True, alpha=0.3)

Z = np.random.standard_normal(100000)
S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
payoffs = np.maximum(S_T - K, 0)
axes[1].hist(S_T, bins=80, density=True, alpha=0.6, color='steelblue', label='$S_T$分布')
axes[1].hist(payoffs[payoffs > 0], bins=80, density=True, alpha=0.6, color='coral', label='正收益部分')
axes[1].axvline(K, color='black', linestyle='--', label=f'K={K}')
axes[1].set_xlabel('终端价格 $S_T$', fontsize=12)
axes[1].set_ylabel('概率密度', fontsize=12)
axes[1].set_title('风险中性测度下终端价格分布', fontsize=13)
axes[1].legend(fontsize=11); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feynman_kac_verification.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 3.1.5 练习题

**练习3.1.1**

证明：对于欧式看跌期权，其价格也满足Black-Scholes方程。写出完整的定解问题。

**练习3.1.2**

考虑支付连续股息率 $q$ 的标的资产，推导此时的Black-Scholes方程，并写出欧式看涨期权的完整定解问题。

**练习3.1.3**

将Black-Scholes方程通过变量替换 $x = \ln(S/K)$，$\tau = \frac{1}{2}\sigma^2(T-t)$，$V = Kv(x, \tau)$ 转化为标准形式，证明可以进一步通过 $v = e^{\alpha x + \beta\tau}u(x, \tau)$ 化为热方程。

**练习3.1.4**

解释为什么在BS方程的推导中，标的资产的漂移率 $\mu$ 被消去了。这对实际交易有什么启示？

**练习3.1.5**

编写Python代码，使用蒙特卡洛方法验证看跌期权的Feynman-Kac表示与BS解析解的一致性。

### 3.1.6 练习题参考答案

**答案3.1.1**

欧式看跌期权价格 $P(S, t)$ 满足与看涨期权相同的BS方程：

$$\frac{\partial P}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 P}{\partial S^2} + rS\frac{\partial P}{\partial S} - rP = 0$$

这是因为Delta对冲的推导过程对任何衍生品都适用，不依赖于具体的到期收益函数。区别在于终值条件和边界条件：

$$
\begin{cases}
\frac{\partial P}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 P}{\partial S^2} + rS\frac{\partial P}{\partial S} - rP = 0, & 0 < S < \infty, \quad 0 < t < T \\[6pt]
P(S, T) = \max(K - S, 0), & \text{终值条件} \\[6pt]
P(0, t) = Ke^{-r(T-t)}, & \text{左边界} \\[6pt]
P(S, t) \to 0 \text{ as } S \to \infty, & \text{右边界}
\end{cases}
$$

**答案3.1.2**

当标的资产支付连续股息率 $q$ 时，Delta对冲组合需要考虑股息收入。经过类似推导，得到：

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r-q)S\frac{\partial V}{\partial S} - rV = 0$$

欧式看涨期权定解问题：

$$
\begin{cases}
\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r-q)S\frac{\partial V}{\partial S} - rV = 0 \\[6pt]
V(S, T) = \max(S - K, 0) \\[6pt]
V(0, t) = 0 \\[6pt]
V(S, t) = S - Ke^{-r(T-t)} \text{ as } S \to \infty
\end{cases}
$$

**答案3.1.3**

令 $x = \ln(S/K)$，$\tau = \frac{1}{2}\sigma^2(T-t)$，$V(S, t) = Kv(x, \tau)$。

计算各偏导数：

$$\frac{\partial V}{\partial t} = -\frac{1}{2}\sigma^2 K \frac{\partial v}{\partial \tau}, \quad \frac{\partial V}{\partial S} = \frac{K}{S}\frac{\partial v}{\partial x}, \quad \frac{\partial^2 V}{\partial S^2} = \frac{K}{S^2}\left(\frac{\partial^2 v}{\partial x^2} - \frac{\partial v}{\partial x}\right)$$

代入BS方程并除以 $\frac{1}{2}\sigma^2 K$：

$$-\frac{\partial v}{\partial \tau} + \frac{\partial^2 v}{\partial x^2} + (k-1)\frac{\partial v}{\partial x} - kv = 0$$

其中 $k = 2r/\sigma^2$。令 $v = e^{\alpha x + \beta\tau}u(x, \tau)$，选择 $\alpha = \frac{1-k}{2}$，$\beta = -\frac{(1+k)^2}{4}$，可得 $\frac{\partial u}{\partial \tau} = \frac{\partial^2 u}{\partial x^2}$。

**答案3.1.4**

漂移率 $\mu$ 被消去是因为Delta对冲消除了随机性。在无套利框架下，期权价格不依赖于投资者对标的资产未来收益率的预期。这对交易的启示是：
1. 定价时不需要估计标的资产的预期收益率
2. 不同投资者即使对 $\mu$ 有不同预期，对期权价格仍有共识
3. 风险中性定价是可行的——我们可以假设任何漂移率（通常取 $r$）来定价

**答案3.1.5**

```python
"""验证看跌期权的Feynman-Kac表示"""
import numpy as np
from scipy.stats import norm

def bs_put_price(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def mc_put_price(S0, K, T, r, sigma, N_sim=100000):
    Z = np.random.standard_normal(N_sim)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(K - S_T, 0)
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_sim)
    return price, se

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
bs_p = bs_put_price(S0, K, T, r, sigma)
mc_p, mc_se = mc_put_price(S0, K, T, r, sigma)
print(f"BS看跌价格: {bs_p:.6f}")
print(f"MC看跌价格: {mc_p:.6f} +/- {mc_se:.6f}")
```

---

## 3.2 有限差分法基础

### 3.2.1 离散化概念

**有限差分法（Finite Difference Method, FDM）** 是求解PDE最直观的数值方法。其核心思想是：

1. **将连续域离散化**：用有限个网格点代替连续的时空域
2. **用差商代替微商**：用有限差分近似偏导数
3. **将PDE转化为代数方程组**：在每个网格点上建立方程
4. **求解代数方程组**：得到每个网格点上的近似解

**为什么需要数值方法？**
- 大多数PDE没有解析解
- 即使有解析解（如BS公式），数值方法可以处理更复杂的情形：美式期权、路径依赖期权、随机波动率模型、多资产期权

### 3.2.2 网格划分

#### 时间网格

将时间区间 $[0, T]$ 均匀划分为 $M$ 个子区间：

$$t_n = n \cdot \Delta t, \quad n = 0, 1, 2, \ldots, M$$

其中 $\Delta t = T/M$。

#### 空间网格

将空间区间 $[0, S_{\max}]$ 均匀划分为 $N$ 个子区间：

$$S_j = j \cdot \Delta S, \quad j = 0, 1, 2, \ldots, N$$

其中 $\Delta S = S_{\max}/N$。

#### 网格点表示

期权价格在网格点 $(j, n)$ 处的值记为：$V_j^n \approx V(S_j, t_n)$

```
空间 S
^
|  V_0^M  V_1^M  V_2^M  ...  V_N^M    (t = T, 终值条件)
|  V_0^{M-1} V_1^{M-1} ...  V_N^{M-1}
|  ...
|  V_0^0  V_1^0  V_2^0  ...  V_N^0    (t = 0, 我们要求的解)
|
+---------------------------------------> 时间 t
```

**注意时间方向：** 在金融中，我们从到期日 $T$ 开始反向推进到当前时刻 $t=0$。

### 3.2.3 差分近似

#### 一阶导数的差分近似

设函数 $f(x)$ 在网格点 $x_{i-1}, x_i, x_{i+1}$ 处的值分别为 $f_{i-1}, f_i, f_{i+1}$，网格间距为 $h = \Delta x$。

**前向差分（Forward Difference）：**

$$f'(x_i) \approx \frac{f_{i+1} - f_i}{h}$$

由泰勒展开：$f(x_i + h) = f(x_i) + hf'(x_i) + \frac{h^2}{2}f''(x_i) + O(h^3)$

截断误差为 $O(h)$，即**一阶精度**。

**后向差分（Backward Difference）：**

$$f'(x_i) \approx \frac{f_i - f_{i-1}}{h}$$

截断误差也是 $O(h)$，**一阶精度**。

**中心差分（Central Difference）：**

$$f'(x_i) \approx \frac{f_{i+1} - f_{i-1}}{2h}$$

截断误差为 $O(h^2)$，即**二阶精度**。

#### 二阶导数的差分近似

$$f''(x_i) \approx \frac{f_{i+1} - 2f_i + f_{i-1}}{h^2}$$

截断误差为 $O(h^2)$，**二阶精度**。

#### 差分近似汇总表

| 导数 | 差分公式 | 精度 |
|------|----------|------|
| $f'(x_i)$ 前向 | $\frac{f_{i+1}-f_i}{h}$ | $O(h)$ |
| $f'(x_i)$ 后向 | $\frac{f_i-f_{i-1}}{h}$ | $O(h)$ |
| $f'(x_i)$ 中心 | $\frac{f_{i+1}-f_{i-1}}{2h}$ | $O(h^2)$ |
| $f''(x_i)$ 中心 | $\frac{f_{i+1}-2f_i+f_{i-1}}{h^2}$ | $O(h^2)$ |

#### Python验证差分精度

```python
"""
验证有限差分近似的精度
"""
import numpy as np
import matplotlib.pyplot as plt

def f(x): return np.sin(x)
def f_prime(x): return np.cos(x)
def f_double_prime(x): return -np.sin(x)

x0 = 1.0
exact_first = f_prime(x0)
exact_second = f_double_prime(x0)
h_values = np.logspace(-1, -8, 8)

errors = {'前向差分': [], '后向差分': [], '中心差分(一阶)': [], '中心差分(二阶)': []}

for h in h_values:
    errors['前向差分'].append(abs((f(x0+h)-f(x0))/h - exact_first))
    errors['后向差分'].append(abs((f(x0)-f(x0-h))/h - exact_first))
    errors['中心差分(一阶)'].append(abs((f(x0+h)-f(x0-h))/(2*h) - exact_first))
    errors['中心差分(二阶)'].append(abs((f(x0+h)-2*f(x0)+f(x0-h))/h**2 - exact_second))

fig, ax = plt.subplots(figsize=(10, 6))
for name, err in errors.items():
    ax.loglog(h_values, err, 'o-', lw=2, ms=6, label=name)
ax.loglog(h_values, h_values, 'k--', alpha=0.5, label='$O(h)$')
ax.loglog(h_values, h_values**2, 'k:', alpha=0.5, label='$O(h^2)$')
ax.set_xlabel('步长 $h$'); ax.set_ylabel('绝对误差')
ax.set_title('差分近似精度验证'); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('fd_accuracy.png', dpi=150); plt.show()
```

### 3.2.4 截断误差与收敛性

#### Lax等价定理（Lax Equivalence Theorem）

对于适定的线性初值问题，一个相容的差分格式收敛的**充分必要条件**是它是稳定的。

这个定理极其重要：要证明数值方法收敛，只需要证明相容性和稳定性。

#### 收敛速度

如果误差满足 $|V_j^n - V(S_j, t_n)| = O(\Delta t^p + \Delta x^q)$，则称格式在时间方向为 $p$ 阶精度，在空间方向为 $q$ 阶精度。

### 3.2.5 练习题

**练习3.2.1** 使用泰勒展开推导前向差分和后向差分的截断误差，证明它们都是一阶精度。

**练习3.2.2** 对于函数 $f(x) = e^x$，在 $x = 0$ 处分别用前向差分、后向差分和中心差分近似 $f'(0)$，取 $h = 0.1, 0.01, 0.001$，验证误差的收敛阶数。

**练习3.2.3** 推导二阶导数的中心差分近似的截断误差，证明其精度为 $O(h^2)$。

**练习3.2.4** 编写Python代码，对函数 $f(x) = \sin(x^2)$ 在 $x = 1$ 处计算一阶和二阶导数的差分近似，绘制误差随步长变化的图。

**练习3.2.5** 讨论Lax等价定理的意义。为什么它对数值PDE求解如此重要？

### 3.2.6 练习题参考答案

**答案3.2.1**

前向差分：$f(x+h) = f(x) + hf'(x) + \frac{h^2}{2}f''(x) + O(h^3)$，所以 $\frac{f(x+h)-f(x)}{h} - f'(x) = \frac{h}{2}f''(x) + O(h^2) = O(h)$。

后向差分：$f(x-h) = f(x) - hf'(x) + \frac{h^2}{2}f''(x) + O(h^3)$，所以 $\frac{f(x)-f(x-h)}{h} - f'(x) = -\frac{h}{2}f''(x) + O(h^2) = O(h)$。

**答案3.2.2**

```python
import numpy as np
f = np.exp; x0 = 0.0; exact = 1.0
for h in [0.1, 0.01, 0.001]:
    fwd = (f(x0+h) - f(x0)) / h
    bwd = (f(x0) - f(x0-h)) / h
    cen = (f(x0+h) - f(x0-h)) / (2*h)
    print(f"h={h:.4f}: 前向误差={abs(fwd-exact):.2e}, 后向误差={abs(bwd-exact):.2e}, 中心误差={abs(cen-exact):.2e}")
# h减10倍时，前向/后向误差减10倍（一阶），中心误差减100倍（二阶）
```

**答案3.2.3**

$f(x+h) + f(x-h) = 2f(x) + h^2 f''(x) + \frac{h^4}{12}f^{(4)}(x) + O(h^6)$

因此 $\frac{f(x+h) - 2f(x) + f(x-h)}{h^2} - f''(x) = \frac{h^2}{12}f^{(4)}(x) + O(h^4) = O(h^2)$。

**答案3.2.4**

```python
import numpy as np; import matplotlib.pyplot as plt
def f(x): return np.sin(x**2)
def fp(x): return 2*x*np.cos(x**2)
def fpp(x): return 2*np.cos(x**2) - 4*x**2*np.sin(x**2)
x0 = 1.0; h_vals = np.logspace(-1, -8, 8)
e1, e2 = [], []
for h in h_vals:
    e1.append(abs((f(x0+h)-f(x0-h))/(2*h) - fp(x0)))
    e2.append(abs((f(x0+h)-2*f(x0)+f(x0-h))/h**2 - fpp(x0)))
plt.loglog(h_vals, e1, 'o-', label='$f\'$ 误差')
plt.loglog(h_vals, e2, 's-', label='$f\'\'$ 误差')
plt.loglog(h_vals, h_vals, 'k--', alpha=0.3); plt.loglog(h_vals, h_vals**2, 'k:', alpha=0.3)
plt.xlabel('h'); plt.ylabel('误差'); plt.legend(); plt.grid(True, alpha=0.3); plt.show()
```

**答案3.2.5**

Lax等价定理将收敛性分解为两个独立且更容易验证的性质：相容性（容易通过泰勒展开验证）和稳定性（可以通过von Neumann分析等方法验证）。这使得我们不需要直接证明收敛性（通常很困难），而是分别证明两个更简单的性质。

---

## 3.3 显式有限差分法（Explicit FDM）

### 3.3.1 离散化BS方程

将BS方程重写为时间反向形式。令 $\tau = T - t$：

$$\frac{\partial V}{\partial \tau} = \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV$$

在网格点 $(S_j, \tau_n)$ 处使用差分近似：

- 时间导数（前向差分）：$\frac{\partial V}{\partial \tau}\bigg|_{j,n} \approx \frac{V_j^{n+1} - V_j^n}{\Delta \tau}$
- 空间一阶导数（中心差分）：$\frac{\partial V}{\partial S}\bigg|_{j,n} \approx \frac{V_{j+1}^n - V_{j-1}^n}{2\Delta S}$
- 空间二阶导数（中心差分）：$\frac{\partial^2 V}{\partial S^2}\bigg|_{j,n} \approx \frac{V_{j+1}^n - 2V_j^n + V_{j-1}^n}{(\Delta S)^2}$

### 3.3.2 显式格式推导

将差分近似代入BS方程，解出 $V_j^{n+1}$：

$$V_j^{n+1} = a_j V_{j-1}^n + b_j V_j^n + c_j V_{j+1}^n$$

其中系数为：

$$a_j = \frac{\Delta \tau}{2} \left(\frac{\sigma^2 S_j^2}{(\Delta S)^2} - \frac{r S_j}{\Delta S}\right), \quad b_j = 1 - \Delta \tau \left(\frac{\sigma^2 S_j^2}{(\Delta S)^2} + r\right), \quad c_j = \frac{\Delta \tau}{2} \left(\frac{\sigma^2 S_j^2}{(\Delta S)^2} + \frac{r S_j}{\Delta S}\right)$$

**直观理解：** 显式方法中，下一时间步的值可以直接由当前时间步的值计算得到，不需要求解方程组。

### 3.3.3 稳定性条件（CFL条件）

显式格式稳定的必要条件是所有系数 $a_j, b_j, c_j$ 非负。由 $b_j \geq 0$ 得到最严格的约束：

$$\boxed{\Delta \tau \leq \frac{(\Delta S)^2}{\sigma^2 S_{\max}^2}}$$

**实际含义：** 如果 $\Delta S$ 减小一半，$\Delta \tau$ 必须减小到四分之一才能保持稳定。

### 3.3.4 Python完整实现欧式期权定价

```python
"""
显式有限差分法（Explicit FDM）定价欧式期权
从到期日反向时间推进到当前时刻
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ==================== 参数设置 ====================
S0 = 100; K = 100; T = 1.0; r = 0.05; sigma = 0.2
S_max = 200; N = 200; M = 2000

dS = S_max / N; dt = T / M
S = np.linspace(0, S_max, N+1)

# ==================== 稳定性检查 ====================
alpha = dt / dS**2
stability_limit = 1.0 / (sigma**2 * S_max**2)
if alpha > stability_limit:
    M = int(T / (stability_limit * dS**2)) + 1
    dt = T / M
    print(f"自动调整M: {M}")

# ==================== 初始化 ====================
V = np.zeros((N+1, M+1))
V[:, M] = np.maximum(S - K, 0)  # 终值条件
V[0, :] = 0                     # 左边界
for n in range(M+1):
    V[N, n] = S_max - K * np.exp(-r * (T - n*dt))  # 右边界

# ==================== 显式时间推进（向量化）====================
j = np.arange(1, N); Sj = j * dS
a = 0.5 * dt * (sigma**2 * Sj**2 / dS**2 - r * Sj / dS)
b = 1 - dt * (sigma**2 * Sj**2 / dS**2 + r)
c = 0.5 * dt * (sigma**2 * Sj**2 / dS**2 + r * Sj / dS)

for n in range(M-1, -1, -1):
    V[1:N, n] = a * V[0:N-1, n+1] + b * V[1:N, n+1] + c * V[2:N+1, n+1]

# ==================== 提取结果 ====================
j0 = int(S0 / dS)
V_exact = V[j0, 0] + (V[j0+1, 0] - V[j0, 0]) * (S0 - S[j0]) / dS

# BS解析解
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print("=" * 60)
print("显式有限差分法 — 欧式看涨期权定价结果")
print("=" * 60)
print(f"显式FDM价格: {V_exact:.6f}")
print(f"BS解析解:    {bs_price:.6f}")
print(f"绝对误差:    {abs(V_exact - bs_price):.6f}")

# ==================== 可视化 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx in [0, M//4, M//2, 3*M//4, M]:
    axes[0, 0].plot(S, V[:, idx], label=f't={T-idx*dt:.2f}')
axes[0, 0].set_xlabel('S'); axes[0, 0].set_ylabel('V')
axes[0, 0].set_title('不同时刻的期权价格'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

bs_curve = np.array([s*norm.cdf((np.log(s/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T)))
                     - K*np.exp(-r*T)*norm.cdf((np.log(s/K)+(r-0.5*sigma**2)*T)/(sigma*np.sqrt(T)))
                     for s in S])
axes[0, 1].plot(S, V[:, 0], 'b-', lw=2, label='显式FDM')
axes[0, 1].plot(S, bs_curve, 'r--', lw=2, label='BS解析解')
axes[0, 1].set_xlabel('S'); axes[0, 1].set_ylabel('V')
axes[0, 1].set_title('FDM vs BS'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].semilogy(S, np.abs(V[:, 0] - bs_curve) + 1e-10, 'g-')
axes[1, 0].set_xlabel('S'); axes[1, 0].set_ylabel('误差')
axes[1, 0].set_title('误差分布'); axes[1, 0].grid(True, alpha=0.3)

delta_fd = (V[2:, 0] - V[:-2, 0]) / (2*dS)
d1_all = (np.log(S[1:-1]/K) + (r+0.5*sigma**2)*T) / (sigma*np.sqrt(T))
axes[1, 1].plot(S[1:-1], delta_fd, 'b-', label='FDM Delta')
axes[1, 1].plot(S[1:-1], norm.cdf(d1_all), 'r--', label='BS Delta')
axes[1, 1].set_xlabel('S'); axes[1, 1].set_ylabel('Delta')
axes[1, 1].set_title('Delta对比'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('explicit_fd_option.png', dpi=150); plt.show()
```

### 3.3.5 练习题

**练习3.3.1** 使用显式FDM对欧式看跌期权进行定价，并与BS解析解对比。

**练习3.3.2** 编写代码测试显式FDM在不满足CFL条件时的行为。

**练习3.3.3** 对显式FDM进行收敛性测试：固定 $\Delta S$ 变化 $\Delta t$，再固定 $\Delta t$ 变化 $\Delta S$。

**练习3.3.4** 考虑支付连续股息率 $q = 0.02$ 的标的资产，修改显式FDM代码。

**练习3.3.5** 使用显式FDM计算Delta和Gamma曲面，与BS解析Greeks对比。

### 3.3.6 练习题参考答案

**答案3.3.1**

```python
"""显式FDM定价欧式看跌期权"""
import numpy as np
from scipy.stats import norm

def explicit_fd_put(S0, K, T, r, sigma, S_max=200, N=200, M=4000):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(K - S, 0)  # 看跌终值条件
    V[0, :] = K * np.exp(-r * (T - np.arange(M+1)*dt))  # 左边界
    V[N, :] = 0  # 右边界
    j = np.arange(1, N); Sj = j*dS
    a = 0.5*dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    b = 1 - dt*(sigma**2*Sj**2/dS**2 + r)
    c = 0.5*dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    for n in range(M-1, -1, -1):
        V[1:N, n] = a*V[0:N-1, n+1] + b*V[1:N, n+1] + c*V[2:N+1, n+1]
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS

def bs_put(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)

print(f"FDM: {explicit_fd_put(100, 100, 1.0, 0.05, 0.2):.6f}")
print(f"BS:  {bs_put(100, 100, 1.0, 0.05, 0.2):.6f}")
```

**答案3.3.2**

```python
"""测试CFL条件违反"""
import numpy as np
def test_cfl(M):
    S0, K, T, r, sigma, S_max, N = 100, 100, 1.0, 0.05, 0.2, 200, 200
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    a = 0.5*dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    b = 1 - dt*(sigma**2*Sj**2/dS**2 + r)
    c = 0.5*dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    print(f"M={M}: b_min={b.min():.4f} {'稳定' if b.min()>=0 else '不稳定!'}")
    for n in range(M-1, -1, -1):
        V[1:N, n] = a*V[0:N-1, n+1] + b*V[1:N, n+1] + c*V[2:N+1, n+1]
    return V[int(S0/dS), 0]

print(test_cfl(4000))  # 稳定
print(test_cfl(100))   # 不稳定，b出现负值
```

**答案3.3.3**

```python
"""显式FDM收敛性测试"""
import numpy as np
from scipy.stats import norm
exact = 100*norm.cdf(0.626657) - 100*np.exp(-0.05)*norm.cdf(0.426657)
print("固定N=200，变化M:")
for M in [500, 1000, 2000, 4000, 8000]:
    p = explicit_fd_call(100, 100, 1.0, 0.05, 0.2, 200, 200, M)
    print(f"  M={M}, 误差={abs(p-exact):.6f}")
print("\n固定M=4000，变化N:")
for N in [50, 100, 200, 400]:
    p = explicit_fd_call(100, 100, 1.0, 0.05, 0.2, 200, N, 4000)
    print(f"  N={N}, 误差={abs(p-exact):.6f}")
```

**答案3.3.4**

```python
"""带连续股息的显式FDM"""
import numpy as np
from scipy.stats import norm

def explicit_fd_call_div(S0, K, T, r, q, sigma, S_max=200, N=200, M=4000):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1):
        V[N, n] = S_max*np.exp(-q*(T-n*dt)) - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    a = 0.5*dt*(sigma**2*Sj**2/dS**2 - (r-q)*Sj/dS)  # r->(r-q)
    b = 1 - dt*(sigma**2*Sj**2/dS**2 + r)
    c = 0.5*dt*(sigma**2*Sj**2/dS**2 + (r-q)*Sj/dS)  # r->(r-q)
    for n in range(M-1, -1, -1):
        V[1:N, n] = a*V[0:N-1, n+1] + b*V[1:N, n+1] + c*V[2:N+1, n+1]
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS

p = explicit_fd_call_div(100, 100, 1.0, 0.05, 0.02, 0.2)
d1 = (np.log(100/100)+(0.05-0.02+0.5*0.04)*1.0)/0.2
d2 = d1 - 0.2
bs = 100*np.exp(-0.02)*norm.cdf(d1) - 100*np.exp(-0.05)*norm.cdf(d2)
print(f"FDM: {p:.6f}, BS: {bs:.6f}")
```

**答案3.3.5**

```python
"""显式FDM计算Greeks"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def explicit_fd_greeks(K, T, r, sigma, S_max=200, N=200, M=4000):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    a = 0.5*dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    b = 1 - dt*(sigma**2*Sj**2/dS**2 + r)
    c = 0.5*dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    for n in range(M-1, -1, -1):
        V[1:N, n] = a*V[0:N-1, n+1] + b*V[1:N, n+1] + c*V[2:N+1, n+1]
    delta = np.zeros(N+1); gamma = np.zeros(N+1)
    delta[1:N] = (V[2:N+1, 0] - V[0:N-1, 0]) / (2*dS)
    gamma[1:N] = (V[2:N+1, 0] - 2*V[1:N, 0] + V[0:N-1, 0]) / dS**2
    return S, V[:, 0], delta, gamma

S, V_fd, delta_fd, gamma_fd = explicit_fd_greeks(100, 1.0, 0.05, 0.2)
d1 = (np.log(S/100) + (0.05+0.5*0.04)*1.0) / 0.2
delta_bs = norm.cdf(d1)
gamma_bs = norm.pdf(d1) / (S * 0.2 * np.sqrt(1.0))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
mask = (S > 50) & (S < 150)
ax1.plot(S[mask], delta_fd[mask], 'b-', label='FDM'); ax1.plot(S[mask], delta_bs[mask], 'r--', label='BS')
ax1.set_title('Delta对比'); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(S[mask], gamma_fd[mask], 'b-', label='FDM'); ax2.plot(S[mask], gamma_bs[mask], 'r--', label='BS')
ax2.set_title('Gamma对比'); ax2.legend(); ax2.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
```

---

## 3.4 隐式有限差分法（Implicit FDM）

### 3.4.1 隐式格式推导

隐式方法的关键区别：**空间导数在新的时间层 $(n+1)$ 处计算**。

$$\frac{V_j^{n+1} - V_j^n}{\Delta \tau} = \frac{1}{2}\sigma^2 S_j^2 \frac{V_{j+1}^{n+1} - 2V_j^{n+1} + V_{j-1}^{n+1}}{(\Delta S)^2} + rS_j \frac{V_{j+1}^{n+1} - V_{j-1}^{n+1}}{2\Delta S} - rV_j^{n+1}$$

整理为：

$$-a_j V_{j-1}^{n+1} + (1 + b_j) V_j^{n+1} - c_j V_{j+1}^{n+1} = V_j^n$$

**关键区别：** 隐式方法中 $V_j^{n+1}$ 不能直接计算，需要求解三对角线性方程组。

### 3.4.2 三对角方程组求解（Thomas算法）

将内部网格点的方程写成矩阵形式，得到三对角系统。**Thomas算法**（追赶法）可以在 $O(N)$ 时间内求解。

**消元过程（Forward Sweep）：**

$$c_i' = \frac{c_i}{d_i - a_i \cdot c_{i-1}'}, \quad d_i' = \frac{r_i - a_i \cdot d_{i-1}'}{d_i - a_i \cdot c_{i-1}'}$$

**回代过程（Back Substitution）：**

$$V_{N-1}^{n+1} = d_{N-1}', \quad V_i^{n+1} = d_i' - c_i' \cdot V_{i+1}^{n+1}$$

### 3.4.3 无条件稳定性

隐式格式是**无条件稳定**的。von Neumann分析给出放大因子：

$$\lambda = \frac{1}{1 + 2\alpha(1-\cos\theta)} \leq 1$$

对所有 $\alpha > 0$ 成立。这意味着可以使用更大的时间步长。

### 3.4.4 Python完整实现

```python
"""
隐式有限差分法（Implicit FDM）定价欧式期权
使用Thomas算法求解三对角方程组
"""
import numpy as np
from scipy.stats import norm

# ==================== Thomas算法 ====================
def thomas_algorithm(a, b, c, d):
    """Thomas算法求解三对角线性方程组 Ax = d"""
    n = len(b)
    c_star = np.zeros(n); d_star = np.zeros(n)
    c_star[0] = c[0] / b[0]; d_star[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i-1] * c_star[i-1]
        c_star[i] = c[i] / denom if i < n-1 else 0
        d_star[i] = (d[i] - a[i-1] * d_star[i-1]) / denom
    x = np.zeros(n); x[-1] = d_star[-1]
    for i in range(n-2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i+1]
    return x

# ==================== 隐式FDM ====================
def implicit_fd_call(S0, K, T, r, sigma, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1):
        V[N, n] = S_max - K * np.exp(-r * (T - n*dt))

    for n in range(M-1, -1, -1):
        j = np.arange(1, N); Sj = j * dS
        aj = 0.5 * dt * (sigma**2 * Sj**2 / dS**2 - r * Sj / dS)
        bj = 1 + dt * (sigma**2 * Sj**2 / dS**2 + r)
        cj = 0.5 * dt * (sigma**2 * Sj**2 / dS**2 + r * Sj / dS)
        rhs = V[1:N, n+1].copy()
        rhs[0] += aj[0] * V[0, n+1]
        rhs[-1] += cj[-1] * V[N, n+1]
        V[1:N, n] = thomas_algorithm(aj, bj, cj, rhs)

    j0 = int(S0 / dS)
    return V[j0, 0] + (V[j0+1, 0] - V[j0, 0]) * (S0 - S[j0]) / dS

# ==================== 运行 ====================
price = implicit_fd_call(100, 100, 1.0, 0.05, 0.2)
d1 = (np.log(100/100) + (0.05+0.5*0.04)*1.0) / 0.2
d2 = d1 - 0.2
bs = 100 * norm.cdf(d1) - 100 * np.exp(-0.05) * norm.cdf(d2)
print(f"隐式FDM: {price:.6f}, BS: {bs:.6f}, 误差: {abs(price-bs):.6f}")
```

### 3.4.5 练习题

**练习3.4.1** 使用隐式FDM定价欧式看跌期权，验证put-call parity。

**练习3.4.2** 实现 `scipy.linalg.solve_banded` 版本，与Thomas算法对比效率。

**练习3.4.3** 对隐式FDM进行收敛性测试，验证时间一阶、空间二阶精度。

**练习3.4.4** 比较显式和隐式方法在相同网格参数下的计算时间和精度。

**练习3.4.5** 使用隐式FDM计算Vega并与BS解析Vega对比。

### 3.4.6 练习题参考答案

**答案3.4.1**

```python
"""隐式FDM验证put-call parity: C - P = S - K*exp(-rT)"""
import numpy as np
from scipy.stats import norm

def implicit_fd(S0, K, T, r, sigma, opt='call', S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    if opt == 'call':
        V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    else:
        V[:, M] = np.maximum(K - S, 0); V[N, :] = 0
    for n in range(M+1):
        t = T - n*dt
        if opt == 'call': V[N, n] = S_max - K*np.exp(-r*t)
        else: V[0, n] = K*np.exp(-r*t)
    for n in range(M-1, -1, -1):
        j = np.arange(1, N); Sj = j*dS
        aj = 0.5*dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
        bj = 1 + dt*(sigma**2*Sj**2/dS**2 + r)
        cj = 0.5*dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
        rhs = V[1:N, n+1].copy()
        rhs[0] += aj[0]*V[0, n+1]; rhs[-1] += cj[-1]*V[N, n+1]
        V[1:N, n] = thomas_algorithm(aj, bj, cj, rhs)
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS

C = implicit_fd(100, 100, 1.0, 0.05, 0.2, 'call')
P = implicit_fd(100, 100, 1.0, 0.05, 0.2, 'put')
print(f"C-P(FDM)={C-P:.6f}, S-Ke^{{-rT}}={100-100*np.exp(-0.05):.6f}")
```

**答案3.4.2**

```python
"""scipy.linalg.solve_banded版本"""
from scipy.linalg import solve_banded
import numpy as np

def implicit_fd_scipy(S0, K, T, r, sigma, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    n_int = N - 1
    for n in range(M-1, -1, -1):
        j = np.arange(1, N); Sj = j*dS
        aj = 0.5*dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
        bj = 1 + dt*(sigma**2*Sj**2/dS**2 + r)
        cj = 0.5*dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
        rhs = V[1:N, n+1].copy()
        rhs[0] += aj[0]*V[0, n+1]; rhs[-1] += cj[-1]*V[N, n+1]
        ab = np.zeros((3, n_int))
        ab[0, 1:] = -cj[:-1]; ab[1, :] = bj; ab[2, :-1] = -aj[1:]
        V[1:N, n] = solve_banded((1, 1), ab, rhs)
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS
```

**答案3.4.3**

```python
"""隐式FDM收敛性测试"""
import numpy as np
from scipy.stats import norm
exact = 100*norm.cdf(0.626657) - 100*np.exp(-0.05)*norm.cdf(0.426657)
print("固定N=200，变化M（时间收敛，预期一阶）:")
prev_err = None
for M in [10, 20, 50, 100, 200, 500]:
    p = implicit_fd(100, 100, 1.0, 0.05, 0.2, S_max=200, N=200, M=M)
    err = abs(p - exact)
    if prev_err: print(f"  M={M}, 误差={err:.6f}, 比率={prev_err/err:.2f}, 阶数={np.log2(prev_err/err):.2f}")
    else: print(f"  M={M}, 误差={err:.6f}")
    prev_err = err
```

**答案3.4.4**

在相同N=200下，显式需要M=4000（CFL），隐式只需M=200。隐式每步Thomas算法O(N)，显式每步O(N)向量运算。总计算量隐式远小于显式，且精度更高。

**答案3.4.5**

```python
"""隐式FDM计算Vega（差分近似dV/dsigma）"""
import numpy as np
from scipy.stats import norm
dsigma = 0.001
V_plus = implicit_fd(100, 100, 1.0, 0.05, 0.2 + dsigma)
V_minus = implicit_fd(100, 100, 1.0, 0.05, 0.2 - dsigma)
vega_fd = (V_plus - V_minus) / (2 * dsigma)
d1 = (np.log(100/100) + (0.05+0.5*0.04)*1.0) / 0.2
vega_bs = 100 * np.sqrt(1.0) * norm.pdf(d1)
print(f"FDM Vega: {vega_fd:.6f}, BS Vega: {vega_bs:.6f}")
```

---

## 3.5 Crank-Nicolson方法

### 3.5.1 显式+隐式的加权平均

Crank-Nicolson（CN）方法是显式和隐式方法的加权平均，取 $\theta = 1/2$：

$$\frac{V_j^{n+1} - V_j^n}{\Delta \tau} = \theta \cdot L[V^{n+1}] + (1-\theta) \cdot L[V^n]$$

其中 $L[V]_j = \frac{1}{2}\sigma^2 S_j^2 \frac{V_{j+1} - 2V_j + V_{j-1}}{(\Delta S)^2} + rS_j \frac{V_{j+1} - V_{j-1}}{2\Delta S} - rV_j$。

### 3.5.2 六点差分格式

CN方法涉及两个时间层各三个空间点，共六个网格点。整理为：

$$-\frac{\alpha_j}{2} V_{j-1}^{n+1} + \left(1 + \beta_j\right) V_j^{n+1} - \frac{\gamma_j}{2} V_{j+1}^{n+1} = \frac{\alpha_j}{2} V_{j-1}^n + \left(1 - \beta_j\right) V_j^n + \frac{\gamma_j}{2} V_{j+1}^n$$

### 3.5.3 精度分析

| 方法 | 时间精度 | 空间精度 | 稳定性 |
|------|----------|----------|--------|
| 显式FDM | $O(\Delta t)$ | $O(\Delta S^2)$ | 条件稳定 |
| 隐式FDM | $O(\Delta t)$ | $O(\Delta S^2)$ | 无条件稳定 |
| **Crank-Nicolson** | **$O(\Delta t^2)$** | $O(\Delta S^2)$ | 无条件稳定 |

CN方法时间精度提高一阶的原因：显式截断误差 $+\frac{\Delta \tau}{2} V_{\tau\tau}$ 与隐式截断误差 $-\frac{\Delta \tau}{2} V_{\tau\tau}$ 平均后恰好抵消。

### 3.5.4 Python完整实现

```python
"""
Crank-Nicolson方法定价欧式期权
"""
import numpy as np
from scipy.stats import norm
import time

def thomas(a, b, c, d):
    n = len(b)
    cs, ds = np.zeros(n), np.zeros(n)
    cs[0] = c[0]/b[0]; ds[0] = d[0]/b[0]
    for i in range(1, n):
        den = b[i] - a[i-1]*cs[i-1]
        cs[i] = c[i]/den if i < n-1 else 0
        ds[i] = (d[i] - a[i-1]*ds[i-1])/den
    x = np.zeros(n); x[-1] = ds[-1]
    for i in range(n-2, -1, -1):
        x[i] = ds[i] - cs[i]*x[i+1]
    return x

def crank_nicolson_call(S0, K, T, r, sigma, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1):
        V[N, n] = S_max - K * np.exp(-r * (T - n*dt))

    j = np.arange(1, N); Sj = j * dS
    aj = dt * (sigma**2 * Sj**2 / dS**2 - r * Sj / dS)
    bj = dt * (sigma**2 * Sj**2 / dS**2 + r)
    cj = dt * (sigma**2 * Sj**2 / dS**2 + r * Sj / dS)

    a_left = -aj / 2; b_left = 1 + bj; c_left = -cj / 2

    for n in range(M-1, -1, -1):
        rhs = (aj/2)*V[0:N-1, n+1] + (1-bj)*V[1:N, n+1] + (cj/2)*V[2:N+1, n+1]
        rhs[0] += (aj[0]/2)*V[0, n]; rhs[-1] += (cj[-1]/2)*V[N, n]
        V[1:N, n] = thomas(a_left, b_left, c_left, rhs)

    j0 = int(S0 / dS)
    return V[j0, 0] + (V[j0+1, 0] - V[j0, 0]) * (S0 - S[j0]) / dS, S, V

# ==================== 运行与对比 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
cn_price, S_grid, V_grid = crank_nicolson_call(S0, K, T, r, sigma)
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print("=" * 60)
print("Crank-Nicolson方法 — 欧式看涨期权定价结果")
print("=" * 60)
print(f"CN价格:   {cn_price:.6f}")
print(f"BS解析解:  {bs_price:.6f}")
print(f"绝对误差:  {abs(cn_price - bs_price):.6f}")
print(f"相对误差:  {abs(cn_price - bs_price)/bs_price*100:.4f}%")
```

### 3.5.5 练习题

**练习3.5.1** 实现一般 $\theta$-方法，测试不同 $\theta$ 值的精度和稳定性。

**练习3.5.2** 对CN方法进行收敛性测试，验证其二阶时间精度。

**练习3.5.3** 使用CN方法定价数字期权，讨论不连续收益时的振荡问题。

**练习3.5.4** 实现CN方法的向量化版本。

**练习3.5.5** 使用CN方法计算Theta并与BS解析Theta对比。

### 3.5.6 练习题参考答案

**答案3.5.1**

```python
"""一般theta-方法"""
import numpy as np
from scipy.stats import norm

def theta_method(S0, K, T, r, sigma, theta, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    aj = dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    bj = dt*(sigma**2*Sj**2/dS**2 + r)
    cj = dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    for n in range(M-1, -1, -1):
        a_L = -theta*aj/2; b_L = 1+theta*bj; c_L = -theta*cj/2
        rhs = (1-theta)*(aj/2)*V[0:N-1, n+1] + (1-(1-theta)*bj)*V[1:N, n+1] + \
              (1-theta)*(cj/2)*V[2:N+1, n+1]
        rhs[0] += theta*(aj[0]/2)*V[0, n]; rhs[-1] += theta*(cj[-1]/2)*V[N, n]
        V[1:N, n] = thomas(a_L, b_L, c_L, rhs)
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS

exact = 100*norm.cdf(0.626657) - 100*np.exp(-0.05)*norm.cdf(0.426657)
print(f"BS解析解: {exact:.6f}")
for theta in [0, 0.25, 0.5, 0.75, 1.0]:
    p = theta_method(100, 100, 1.0, 0.05, 0.2, theta)
    print(f"theta={theta:.2f}: 价格={p:.6f}, 误差={abs(p-exact):.6f}")
```

**答案3.5.2**

```python
"""CN时间收敛性测试（固定N=1000）"""
import numpy as np
from scipy.stats import norm
exact = 100*norm.cdf(0.626657) - 100*np.exp(-0.05)*norm.cdf(0.426657)
prev_err = None
for M in [5, 10, 20, 40, 80, 160, 320]:
    p = theta_method(100, 100, 1.0, 0.05, 0.2, 0.5, N=1000, M=M)
    err = abs(p - exact)
    if prev_err: print(f"M={M}, 误差={err:.6f}, 比率={prev_err/err:.2f}, 阶数={np.log2(prev_err/err):.2f}")
    else: print(f"M={M}, 误差={err:.6f}")
    prev_err = err
# 比率应接近4（二阶精度）
```

**答案3.5.3**

CN方法在不连续收益（如数字期权）附近会出现数值振荡。这是因为CN方法的高精度特性会"看到"不连续性并产生overshoot/undershoot。解决方案是使用**Rannacher smoothing**：前几步（通常2-4步）使用纯隐式方法（$\theta=1$），之后再切换到CN。隐式方法的数值扩散可以平滑初始不连续性。

**答案3.5.4**

```python
"""CN方法向量化版本"""
def cn_vectorized(S0, K, T, r, sigma, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    aj = dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    bj = dt*(sigma**2*Sj**2/dS**2 + r)
    cj = dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    a_L = -aj/2; b_L = 1+bj; c_L = -cj/2
    r_a = aj/2; r_b = 1-bj; r_c = cj/2  # 预计算右边系数
    for n in range(M-1, -1, -1):
        rhs = r_a*V[0:N-1, n+1] + r_b*V[1:N, n+1] + r_c*V[2:N+1, n+1]
        rhs[0] += (aj[0]/2)*V[0, n]; rhs[-1] += (cj[-1]/2)*V[N, n]
        V[1:N, n] = thomas(a_L, b_L, c_L, rhs)
    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS
```

**答案3.5.5**

```python
"""CN方法计算Theta"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def cn_theta(K, T, r, sigma, S_max=200, N=200, M=200):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0); V[0, :] = 0
    for n in range(M+1): V[N, n] = S_max - K*np.exp(-r*(T-n*dt))
    j = np.arange(1, N); Sj = j*dS
    aj = dt*(sigma**2*Sj**2/dS**2 - r*Sj/dS)
    bj = dt*(sigma**2*Sj**2/dS**2 + r)
    cj = dt*(sigma**2*Sj**2/dS**2 + r*Sj/dS)
    a_L = -aj/2; b_L = 1+bj; c_L = -cj/2
    for n in range(M-1, -1, -1):
        rhs = (aj/2)*V[0:N-1, n+1] + (1-bj)*V[1:N, n+1] + (cj/2)*V[2:N+1, n+1]
        rhs[0] += (aj[0]/2)*V[0, n]; rhs[-1] += (cj[-1]/2)*V[N, n]
        V[1:N, n] = thomas(a_L, b_L, c_L, rhs)
    theta = (V[:, 1] - V[:, 0]) / dt
    return S, V[:, 0], theta

S, V_cn, theta_cn = cn_theta(100, 1.0, 0.05, 0.2)
d1 = (np.log(S/100) + (0.05+0.5*0.04)*1.0) / 0.2
d2 = d1 - 0.2
theta_bs = -(S*norm.pdf(d1)*0.2/(2*np.sqrt(1.0)) - 0.05*100*np.exp(-0.05)*norm.cdf(d2))
mask = (S > 50) & (S < 150)
plt.plot(S[mask], theta_cn[mask], 'b-', label='CN Theta')
plt.plot(S[mask], theta_bs[mask], 'r--', label='BS Theta')
plt.xlabel('S'); plt.ylabel('Theta'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('Theta对比'); plt.show()
```

---

## 3.6 三种方法对比

### 3.6.1 精度、稳定性、计算效率对比

| 特性 | 显式FDM | 隐式FDM | Crank-Nicolson |
|------|---------|---------|----------------|
| 时间精度 | $O(\Delta t)$ | $O(\Delta t)$ | $O(\Delta t^2)$ |
| 空间精度 | $O(\Delta S^2)$ | $O(\Delta S^2)$ | $O(\Delta S^2)$ |
| 稳定性 | 条件稳定（CFL） | 无条件稳定 | 无条件稳定 |
| 每步计算量 | $O(N)$ | $O(N)$ | $O(N)$ |
| 总计算量 | 大（需满足CFL） | 中等 | 最小（同等精度下） |
| 实现难度 | 简单 | 中等 | 中等 |

**选择建议：**
- **快速原型**：显式方法
- **一般用途**：Crank-Nicolson（精度最高）
- **不连续收益**：隐式方法或CN + Rannacher smoothing

### 3.6.2 不同参数下的数值实验

```python
"""
三种有限差分方法全面对比实验
"""
import numpy as np
from scipy.stats import norm
import time

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
S_max = 200
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print("=" * 80)
print(f"三种FDM方法对比 (BS={bs_price:.6f})")
print("=" * 80)

configs = [('粗网格', 50, 50, 1000), ('中网格', 100, 100, 2000),
           ('细网格', 200, 200, 4000), ('极细网格', 400, 400, 8000)]

for name, N, M, M_exp in configs:
    t0 = time.time()
    p_exp = explicit_fd(S0, K, T, r, sigma, S_max, N, M_exp)
    t_exp = time.time() - t0
    t0 = time.time()
    p_imp = implicit_fd(S0, K, T, r, sigma, S_max, N, M)
    t_imp = time.time() - t0
    t0 = time.time()
    p_cn = crank_nicolson(S0, K, T, r, sigma, S_max, N, M)
    t_cn = time.time() - t0

    print(f"\n--- {name} (N={N}) ---")
    print(f"  显式: M={M_exp:4d}, 价格={p_exp:.6f}, 误差={abs(p_exp-bs_price):.2e}, {t_exp*1000:.1f}ms")
    print(f"  隐式: M={M:4d}, 价格={p_imp:.6f}, 误差={abs(p_imp-bs_price):.2e}, {t_imp*1000:.1f}ms")
    print(f"  CN:   M={M:4d}, 价格={p_cn:.6f}, 误差={abs(p_cn-bs_price):.2e}, {t_cn*1000:.1f}ms")
```

### 3.6.3 与Black-Scholes解析解的误差分析

误差来源：
1. **空间离散化误差**：$O((\Delta S)^2)$
2. **时间离散化误差**：$O(\Delta t)$（显式/隐式）或 $O((\Delta t)^2)$（CN）
3. **边界误差**：有限 $S_{\max}$ 引入的截断误差
4. **插值误差**：$S_0$ 不在网格点上时的线性插值误差

**减少误差的策略：** 增大 $N$ 和 $M$、使用CN方法、增大 $S_{\max}$、使用对数空间网格。

### 3.6.4 练习题

**练习3.6.1** 编写完整的对比实验代码，绘制三种方法在不同网格密度下的误差收敛图。

**练习3.6.2** 测试三种方法在极端参数下的表现：高波动率（$\sigma = 0.5$）、短期期权（$T = 0.1$）、深度虚值（$S_0 = 70$）。

**练习3.6.3** 实现对数空间网格（$x = \ln S$），比较均匀网格和对数网格的精度。

**练习3.6.4** 使用三种方法计算并对比Rho ($\partial V / \partial r$)。

**练习3.6.5** 讨论为什么CN方法在处理不连续收益时会出现振荡，以及Rannacher smoothing如何解决。

### 3.6.5 练习题参考答案

**答案3.6.1**

```python
"""三种方法收敛性对比图"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

Ns = [20, 40, 80, 160, 320]
errors_exp, errors_imp, errors_cn = [], [], []
for N in Ns:
    p_exp = explicit_fd(S0, K, T, r, sigma, 200, N, int(4000*N/200))
    p_imp = implicit_fd(S0, K, T, r, sigma, 200, N, 200)
    p_cn = crank_nicolson(S0, K, T, r, sigma, 200, N, 200)
    errors_exp.append(abs(p_exp - bs_price))
    errors_imp.append(abs(p_imp - bs_price))
    errors_cn.append(abs(p_cn - bs_price))

plt.figure(figsize=(10, 6))
plt.loglog([200/n for n in Ns], errors_exp, 'o-', lw=2, label='显式FDM')
plt.loglog([200/n for n in Ns], errors_imp, 's-', lw=2, label='隐式FDM')
plt.loglog([200/n for n in Ns], errors_cn, '^-', lw=2, label='Crank-Nicolson')
plt.loglog([200/n for n in Ns], [200/n for n in Ns], 'k--', alpha=0.3, label='$O(h)$')
plt.loglog([200/n for n in Ns], [(200/n)**2 for n in Ns], 'k:', alpha=0.3, label='$O(h^2)$')
plt.xlabel('$\Delta S$'); plt.ylabel('绝对误差')
plt.title('三种FDM方法收敛性对比')
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig('fdm_convergence.png', dpi=150); plt.show()
```

**答案3.6.2**

```python
"""极端参数测试"""
import numpy as np
from scipy.stats import norm

def test_extreme(S0, K, T, r, sigma, desc):
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    bs = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    p_exp = explicit_fd(S0, K, T, r, sigma, 400, 400, 16000)
    p_imp = implicit_fd(S0, K, T, r, sigma, 400, 400, 400)
    p_cn = crank_nicolson(S0, K, T, r, sigma, 400, 400, 400)
    print(f"{desc}: BS={bs:.6f}")
    print(f"  显式误差={abs(p_exp-bs):.2e}, 隐式误差={abs(p_imp-bs):.2e}, CN误差={abs(p_cn-bs):.2e}")

test_extreme(100, 100, 1.0, 0.05, 0.5, "高波动率sigma=0.5")
test_extreme(100, 100, 0.1, 0.05, 0.2, "短期T=0.1")
test_extreme(70, 100, 1.0, 0.05, 0.2, "深度虚值S=70")
```

**答案3.6.3**

对数空间网格将 $S$ 轴替换为 $x = \ln S$，使得网格在 $S_0$ 附近更密集。在均匀 $x$ 网格上，每个 $\Delta x$ 对应的 $\Delta S / S = e^{\Delta x} - 1 \approx \Delta x$，即相对步长恒定。这对于期权定价特别有利，因为期权价值对 $S$ 的敏感度（Delta）在 $S_0$ 附近最大。实现时需要将BS方程中的 $S \frac{\partial}{\partial S}$ 和 $S^2 \frac{\partial^2}{\partial S^2}$ 转换为对 $x$ 的导数。

**答案3.6.4**

```python
"""三种方法计算Rho（差分近似dV/dr）"""
import numpy as np
from scipy.stats import norm
dr = 0.0001
V_plus_exp = explicit_fd(100, 100, 1.0, 0.05+dr, 0.2, 200, 200, 4000)
V_minus_exp = explicit_fd(100, 100, 1.0, 0.05-dr, 0.2, 200, 200, 4000)
rho_exp = (V_plus_exp - V_minus_exp) / (2*dr)

d1 = (np.log(100/100) + (0.05+0.5*0.04)*1.0) / 0.2
d2 = d1 - 0.2
rho_bs = 100*1.0*np.exp(-0.05)*norm.cdf(d2) - 100*np.exp(-0.05)*norm.cdf(d2)
print(f"显式Rho: {rho_exp:.6f}, BS Rho: {rho_bs:.6f}")
```

**答案3.6.5**

CN方法的高精度特性使其能"感知"到不连续性，从而产生Gibbs现象式的振荡。Rannacher smoothing的原理是：在时间步进的前几步（通常2-4步）使用纯隐式方法（$\theta=1$），隐式方法的数值扩散（$\Delta t$ 量级）可以快速平滑初始不连续性，之后切换到CN方法继续高精度计算。这样既避免了振荡，又保持了CN的高精度。

---

## 3.7 自由边界问题

### 3.7.1 美式期权的自由边界

#### 美式期权与欧式期权的区别

**欧式期权**只能在到期日 $T$ 行权。**美式期权**可以在到期日之前的任何时间行权。这引入了**提前行权（Early Exercise）**的可能性。

#### 最优行权边界（Optimal Exercise Boundary）

对于美式看跌期权，存在一个**最优行权边界** $S_f(t)$（也称自由边界），使得：

- 当 $S < S_f(t)$ 时，立即行权是最优的，期权价值 $P(S, t) = K - S$
- 当 $S > S_f(t)$ 时，继续持有是最优的，期权价值 $P(S, t) > K - S$

在持有区域，期权价值满足BS-PDE：

$$\frac{\partial P}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 P}{\partial S^2} + rS\frac{\partial P}{\partial S} - rP = 0$$

附加约束条件：

$$P(S, t) \geq K - S \quad \text{（提前行权约束）}$$

在最优行权边界上，满足**平滑粘贴条件（Smooth Pasting Condition）**：

$$P(S_f(t), t) = K - S_f(t) \quad \text{（价值匹配）}$$

$$\frac{\partial P}{\partial S}\bigg|_{S=S_f(t)} = -1 \quad \text{（Delta连续）}$$

**直观理解：** 如果在 $S_f(t)$ 处Delta不连续（即不满足平滑粘贴条件），则存在套利机会。投资者可以在 $S_f(t)$ 附近通过微小调整持仓来获取无风险利润。

#### 自由边界的性质

- $S_f(t)$ 是时间 $t$ 的单调递增函数（对看跌期权）
- 在到期日 $T$，$S_f(T) = K$（对看跌期权）
- 当 $t \to 0$（距到期日很远），$S_f(0)$ 趋近于某个常数

### 3.7.2 穿透方法（Penalty Method）

#### 基本思想

穿透方法将自由边界问题转化为固定边界问题，通过在PDE中添加**惩罚项**来强制执行提前行权约束。

修改后的PDE：

$$\frac{\partial P}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 P}{\partial S^2} + rS\frac{\partial P}{\partial S} - rP - \frac{\rho}{\Delta \tau} \max(K - S - P, 0) = 0$$

其中 $\rho > 0$ 是惩罚参数。

**直观理解：** 当 $P < K - S$（违反约束）时，惩罚项产生一个正的"力"，将 $P$ 推向 $K - S$。当 $P \geq K - S$ 时，惩罚项为零，PDE退化为标准BS方程。

#### 惩罚参数的选择

- $\rho$ 太小：约束执行不充分，期权价值偏低
- $\rho$ 太大：方程变得刚硬（stiff），数值求解困难
- 经验选择：$\rho = 10 \sim 100$

### 3.7.3 Python实现美式期权FDM定价

```python
"""
美式期权FDM定价 — 穿透方法（Penalty Method）
使用Crank-Nicolson格式 + 惩罚项
"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def thomas(a, b, c, d):
    """Thomas算法"""
    n = len(b)
    cs, ds = np.zeros(n), np.zeros(n)
    cs[0] = c[0]/b[0]; ds[0] = d[0]/b[0]
    for i in range(1, n):
        den = b[i] - a[i-1]*cs[i-1]
        cs[i] = c[i]/den if i < n-1 else 0
        ds[i] = (d[i] - a[i-1]*ds[i-1])/den
    x = np.zeros(n); x[-1] = ds[-1]
    for i in range(n-2, -1, -1):
        x[i] = ds[i] - cs[i]*x[i+1]
    return x

def american_put_fd(S0, K, T, r, sigma, S_max=200, N=200, M=200, rho=100.0):
    """
    美式看跌期权FDM定价（穿透方法）
    """
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))

    # 终值条件
    V[:, M] = np.maximum(K - S, 0)

    # 边界条件
    V[0, :] = K  # 看跌期权左边界（S=0时立即行权）
    V[N, :] = 0  # 右边界

    # 预计算系数
    j = np.arange(1, N); Sj = j * dS
    aj = dt * (sigma**2 * Sj**2 / dS**2 - r * Sj / dS)
    bj = dt * (sigma**2 * Sj**2 / dS**2 + r)
    cj = dt * (sigma**2 * Sj**2 / dS**2 + r * Sj / dS)

    a_left = -aj / 2; b_left = 1 + bj; c_left = -cj / 2

    # 时间推进
    for n in range(M-1, -1, -1):
        # CN格式右端
        rhs = (aj/2)*V[0:N-1, n+1] + (1-bj)*V[1:N, n+1] + (cj/2)*V[2:N+1, n+1]
        rhs[0] += (aj[0]/2)*V[0, n]
        rhs[-1] += (cj[-1]/2)*V[N, n]

        # 求解CN方程组
        V[1:N, n] = thomas(a_left, b_left, c_left, rhs)

        # 施加提前行权约束（穿透方法）
        payoff = np.maximum(K - S, 0)
        penalty = (rho / dt) * np.maximum(payoff[1:N] - V[1:N, n], 0)
        V[1:N, n] += dt * penalty

        # 直接约束（确保不违反）
        V[:, n] = np.maximum(V[:, n], payoff)

    # 提取结果
    j0 = int(S0 / dS)
    if j0 < N:
        return V[j0, 0] + (V[j0+1, 0] - V[j0, 0]) * (S0 - S[j0]) / dS, S, V
    return V[j0, 0], S, V

# ==================== 运行 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
am_price, S_grid, V_grid = american_put_fd(S0, K, T, r, sigma)

# Bjerksund-Stensland近似解（美式看跌期权近似）
def bjerksund_stensland_put(S, K, T, r, q, sigma):
    """Bjerksund-Stensland美式看跌期权近似"""
    # 简化版：使用CRR二叉树作为参考
    return None  # 此处用二叉树代替

# 使用二叉树作为参考解
def binomial_american_put(S0, K, T, r, sigma, N_steps=5000):
    """CRR二叉树定价美式看跌期权"""
    dt = T / N_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    # 终端值
    V = np.maximum(K - S0 * d**np.arange(N_steps+1) * u**np.arange(N_steps+1)[::-1], 0)
    # 反向归纳
    for i in range(N_steps-1, -1, -1):
        S_vec = S0 * d**np.arange(i+1) * u**np.arange(i+1)[::-1]
        V = np.exp(-r*dt) * (p * V[1:] + (1-p) * V[:-1])
        V = np.maximum(V, K - S_vec)  # 提前行权
    return V[0]

bt_price = binomial_american_put(S0, K, T, r, sigma)
eu_price = K * np.exp(-r*T) * norm.cdf(-(np.log(S0/K)+(r-0.5*sigma**2)*T)/(sigma*np.sqrt(T))) \
           - S0 * norm.cdf(-(np.log(S0/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T)))

print("=" * 60)
print("美式看跌期权定价结果")
print("=" * 60)
print(f"FDM穿透方法: {am_price:.6f}")
print(f"二叉树参考:  {bt_price:.6f}")
print(f"欧式解析解:  {eu_price:.6f}")
print(f"提前行权溢价: {am_price - eu_price:.6f}")

# ==================== 可视化 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. 不同时刻的期权价值
for idx in [0, 50, 100, 150, 200]:
    t_val = T - idx * T/200
    axes[0, 0].plot(S_grid, V_grid[:, idx], label=f't={t_val:.2f}')
axes[0, 0].plot(S_grid, np.maximum(K - S_grid, 0), 'k--', label='到期收益')
axes[0, 0].set_xlabel('S'); axes[0, 0].set_ylabel('V')
axes[0, 0].set_title('美式看跌期权：不同时刻价值')
axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

# 2. 最优行权边界
# 找到每个时间步上 V(S,t) = K-S 的点
exercise_boundary = []
for n in range(M+1):
    for j in range(N, 0, -1):
        if V_grid[j, n] > K - S_grid[j] + 0.01:
            exercise_boundary.append(S_grid[j])
            break
    else:
        exercise_boundary.append(0)

t_array = np.array([T - n*T/M for n in range(M+1)])
axes[0, 1].plot(t_array, exercise_boundary, 'b-', lw=2)
axes[0, 1].set_xlabel('时间 t'); axes[0, 1].set_ylabel('$S_f(t)$')
axes[0, 1].set_title('最优行权边界')
axes[0, 1].grid(True, alpha=0.3)

# 3. 美式 vs 欧式对比
eu_V = np.zeros((N+1, M+1))
eu_V[:, M] = np.maximum(K - S_grid, 0)
eu_V[0, :] = K * np.exp(-r * (T - t_array))
eu_V[N, :] = 0
for n in range(M-1, -1, -1):
    j = np.arange(1, N); Sj = j * S_max/N
    aj = (T/M) * (sigma**2 * Sj**2 / (S_max/N)**2 - r * Sj / (S_max/N))
    bj = (T/M) * (sigma**2 * Sj**2 / (S_max/N)**2 + r)
    cj = (T/M) * (sigma**2 * Sj**2 / (S_max/N)**2 + r * Sj / (S_max/N))
    rhs = (aj/2)*eu_V[0:N-1, n+1] + (1-bj)*eu_V[1:N, n+1] + (cj/2)*eu_V[2:N+1, n+1]
    rhs[0] += (aj[0]/2)*eu_V[0, n]; rhs[-1] += (cj[-1]/2)*eu_V[N, n]
    eu_V[1:N, n] = thomas(-aj/2, 1+bj, -cj/2, rhs)

axes[1, 0].plot(S_grid, V_grid[:, 0], 'b-', lw=2, label='美式FDM')
axes[1, 0].plot(S_grid, eu_V[:, 0], 'r--', lw=2, label='欧式FDM')
axes[1, 0].plot(S_grid, np.maximum(K - S_grid, 0), 'k:', label='内在价值')
axes[1, 0].set_xlabel('S'); axes[1, 0].set_ylabel('V')
axes[1, 0].set_title('美式 vs 欧式看跌期权')
axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

# 4. 提前行权溢价
axes[1, 1].plot(S_grid, V_grid[:, 0] - eu_V[:, 0], 'g-', lw=2)
axes[1, 1].set_xlabel('S'); axes[1, 1].set_ylabel('提前行权溢价')
axes[1, 1].set_title('美式 - 欧式 期权价值差')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('american_put_fd.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 3.7.4 练习题

**练习3.7.1** 使用穿透方法定价美式看涨期权（支付股息时才有提前行权价值）。设 $q = 0.03$，$S_0 = 100$，$K = 100$。

**练习3.7.2** 研究惩罚参数 $\rho$ 对美式期权价格的影响。绘制价格随 $\rho$ 变化的图。

**练习3.7.3** 实现美式期权的**投影方法（Projected SOR方法）**，与穿透方法对比。

**练习3.7.4** 计算并绘制美式看跌期权的Delta曲面，讨论在最优行权边界附近的Delta行为。

**练习3.7.5** 实现美式期权定价的**二叉树方法**（CRR模型），与FDM穿透方法对比精度和计算效率。

### 3.7.5 练习题参考答案

**答案3.7.1**

```python
"""美式看涨期权FDM（带股息）"""
import numpy as np

def american_call_div_fd(S0, K, T, r, q, sigma, S_max=200, N=200, M=200, rho=100):
    dS, dt = S_max/N, T/M
    S = np.linspace(0, S_max, N+1)
    V = np.zeros((N+1, M+1))
    V[:, M] = np.maximum(S - K, 0)
    V[0, :] = 0
    for n in range(M+1):
        V[N, n] = S_max*np.exp(-q*(T-n*dt)) - K*np.exp(-r*(T-n*dt))

    j = np.arange(1, N); Sj = j*dS
    aj = dt*(sigma**2*Sj**2/dS**2 - (r-q)*Sj/dS)
    bj = dt*(sigma**2*Sj**2/dS**2 + r)
    cj = dt*(sigma**2*Sj**2/dS**2 + (r-q)*Sj/dS)
    a_L = -aj/2; b_L = 1+bj; c_L = -cj/2

    for n in range(M-1, -1, -1):
        rhs = (aj/2)*V[0:N-1, n+1] + (1-bj)*V[1:N, n+1] + (cj/2)*V[2:N+1, n+1]
        rhs[0] += (aj[0]/2)*V[0, n]; rhs[-1] += (cj[-1]/2)*V[N, n]
        V[1:N, n] = thomas(a_L, b_L, c_L, rhs)
        payoff = np.maximum(S - K, 0)
        V[:, n] = np.maximum(V[:, n], payoff)

    j0 = int(S0/dS)
    return V[j0, 0] + (V[j0+1, 0]-V[j0, 0])*(S0-S[j0])/dS

price = american_call_div_fd(100, 100, 1.0, 0.05, 0.03, 0.2)
print(f"美式看涨(带股息): {price:.6f}")
```

**答案3.7.2**

```python
"""惩罚参数rho的影响"""
import numpy as np
import matplotlib.pyplot as plt

rhos = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
prices = []
for rho in rhos:
    p, _, _ = american_put_fd(100, 100, 1.0, 0.05, 0.2, rho=rho)
    prices.append(p)

plt.figure(figsize=(10, 5))
plt.semilogx(rhos, prices, 'bo-', lw=2)
plt.axhline(y=bt_price, color='r', linestyle='--', label='二叉树参考')
plt.xlabel('惩罚参数 $\\rho$'); plt.ylabel('美式看跌价格')
plt.title('惩罚参数对价格的影响'); plt.legend(); plt.grid(True, alpha=0.3)
plt.show()
# rho太小价格偏低，rho太大价格收敛但计算变慢
```

**答案3.7.3**

投影方法（Projected SOR）在每一步求解线性方程组后，将解投影到约束集 $V \geq K - S$ 上，然后使用SOR迭代直到收敛。相比穿透方法，投影方法更精确但实现更复杂。

**答案3.7.4**

```python
"""美式看跌期权Delta"""
S, V, _ = american_put_fd(100, 100, 1.0, 0.05, 0.2)
delta = np.zeros(len(S))
delta[1:-1] = (V[2:] - V[:-2]) / (2 * S_max/200)
import matplotlib.pyplot as plt
plt.plot(S, delta, 'b-', lw=2, label='美式Delta')
# 在最优行权边界附近，Delta从-1跳变到大于-1的值
plt.axhline(y=-1, color='r', linestyle='--', label='行权区域Delta=-1')
plt.xlabel('S'); plt.ylabel('Delta'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('美式看跌期权Delta'); plt.show()
```

**答案3.7.5**

```python
"""CRR二叉树定价美式看跌期权"""
import numpy as np

def binomial_american_put(S0, K, T, r, sigma, N=5000):
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt)); d = 1/u
    p = (np.exp(r*dt) - d) / (u - d)
    V = np.maximum(K - S0 * d**np.arange(N+1) * u**np.arange(N+1)[::-1], 0)
    for i in range(N-1, -1, -1):
        S_vec = S0 * d**np.arange(i+1) * u**np.arange(i+1)[::-1]
        V = np.exp(-r*dt) * (p*V[1:] + (1-p)*V[:-1])
        V = np.maximum(V, K - S_vec)
    return V[0]

import time
t0 = time.time()
bt = binomial_american_put(100, 100, 1.0, 0.05, 0.2)
t_bt = time.time() - t0
t0 = time.time()
fd, _, _ = american_put_fd(100, 100, 1.0, 0.05, 0.2)
t_fd = time.time() - t0
print(f"二叉树: {bt:.6f} ({t_bt*1000:.1f}ms)")
print(f"FDM:    {fd:.6f} ({t_fd*1000:.1f}ms)")
print(f"差异:   {abs(bt-fd):.6f}")
```

---

## Module 3 总结

本模块系统学习了偏微分方程（PDE）和有限差分法（FDM）在金融衍生品定价中的应用：

1. **PDE基础**：理解了BS方程的推导（Delta对冲 + 无套利）和Feynman-Kac定理（PDE与期望的等价性）
2. **差分近似**：掌握了前向、后向、中心差分的精度分析
3. **三种FDM格式**：显式（简单但条件稳定）、隐式（无条件稳定）、CN（最高精度）
4. **自由边界问题**：使用穿透方法处理美式期权的提前行权

**关键要点：**
- PDE方法和蒙特卡洛方法在Feynman-Kac定理下是等价的
- CN方法是实际应用中最常用的FDM格式
- 美式期权的自由边界是数值求解的主要挑战
- Thomas算法是求解三对角系统的最优方法

---

*下一模块（Module 4）将学习蒙特卡洛方法，与PDE方法形成互补。*

---

# CQF自学教程：Module 4 — 蒙特卡洛方法

> **Certificate in Quantitative Finance (CQF) 自学系列教程**
> 本模块系统讲解蒙特卡洛方法（Monte Carlo Method）在金融衍生品定价和风险管理中的应用。从随机数生成基础出发，逐步深入路径模拟、期权定价、方差缩减技术、美式期权LSMC方法以及希腊值估计。

---

## 目录

- [4.1 蒙特卡洛方法基础](#41-蒙特卡洛方法基础)
- [4.2 随机数生成](#42-随机数生成)
- [4.3 路径模拟](#43-路径模拟)
- [4.4 蒙特卡洛期权定价](#44-蒙特卡洛期权定价)
- [4.5 美式期权蒙特卡洛](#45-美式期权蒙特卡洛)
- [4.6 方差缩减技术](#46-方差缩减技术)
- [4.7 希腊值蒙特卡洛估计](#47-希腊值蒙特卡洛估计)

---

## 4.1 蒙特卡洛方法基础

### 4.1.1 蒙特卡洛方法的思想起源

**蒙特卡洛方法（Monte Carlo Method）** 是一类通过随机采样来估计数值结果的计算算法。其名称来源于摩纳哥的蒙特卡洛赌场，由Stanislaw Ulam、John von Neumann和Nicholas Metropolis在1940年代于曼哈顿计划中发展。

**核心思想：**

1. 构造一个与待求解问题相关的概率模型
2. 对该概率模型进行大量随机抽样
3. 用样本的统计量（均值、方差等）作为问题的近似解

**在金融中的应用起源：**

1977年，Phelim Boyle发表了开创性论文"Options: A Monte Carlo Approach"，首次将蒙特卡洛方法应用于期权定价。此后，MC方法成为金融工程中最重要和最通用的数值方法之一。

### 4.1.2 大数定律与蒙特卡洛收敛性

#### 大数定律（Law of Large Numbers）

设 $X_1, X_2, \ldots, X_N$ 是独立同分布（i.i.d.）的随机变量，期望为 $\mu = \mathbb{E}[X_i]$，方差为 $\sigma^2 = \text{Var}(X_i)$。

**弱大数定律：**

$$\bar{X}_N = \frac{1}{N}\sum_{i=1}^{N} X_i \xrightarrow{P} \mu \quad \text{当} \quad N \to \infty$$

**强大数定律：**

$$\bar{X}_N \xrightarrow{a.s.} \mu \quad \text{当} \quad N \to \infty$$

#### 中心极限定理（Central Limit Theorem）

$$\sqrt{N}(\bar{X}_N - \mu) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$$

即当 $N$ 充分大时：

$$\bar{X}_N \approx \mathcal{N}\left(\mu, \frac{\sigma^2}{N}\right)$$

**蒙特卡洛估计的标准误差：**

$$\text{SE}(\bar{X}_N) = \frac{\sigma}{\sqrt{N}}$$

**置信区间（95%）：**

$$\mu \in \left[\bar{X}_N - 1.96 \cdot \frac{\sigma}{\sqrt{N}}, \quad \bar{X}_N + 1.96 \cdot \frac{\sigma}{\sqrt{N}}\right]$$

### 4.1.3 蒙特卡洛在金融中的应用场景

1. **期权定价**：欧式期权、路径依赖期权、高维期权
2. **风险度量**：VaR（Value at Risk）、CVaR（Conditional VaR）
3. **信用风险**：CDO定价、违约概率估计
4. **希腊值计算**：Delta、Gamma、Vega等敏感性分析
5. **投资组合优化**：随机规划、情景分析

**蒙特卡洛方法的优势：**
- 维度无关性：计算量与维度（资产数量）的关系是多项式的，而非指数的
- 灵活性：可以处理复杂的收益结构、随机波动率等
- 路径依赖：天然适合路径依赖期权

**蒙特卡洛方法的劣势：**
- 收敛速度慢：$O(1/\sqrt{N})$
- 美式期权：需要特殊处理（LSMC方法）
- 实时性差：高精度需要大量模拟

### 4.1.4 收敛速度分析（O(1/sqrt(N))）

蒙特卡洛方法的误差以 $O(1/\sqrt{N})$ 的速度收敛，这是其最大的缺点。

**与其他方法的对比：**

| 方法 | 收敛速度 | 维度依赖 |
|------|----------|----------|
| 蒙特卡洛 | $O(N^{-1/2})$ | 弱（多项式） |
| 有限差分 | $O(N^{-p})$（$p$取决于格式） | 强（指数） |
| 数值积分 | $O(N^{-k/d})$（$d$为维度） | 强（指数） |

**关键洞察：** 对于低维问题（1-3维），FDM通常更高效。对于高维问题（>3维），MC方法的优势显现，因为其收敛速度不依赖于维度。

**提高MC精度的途径：**
1. 增加模拟次数 $N$（效果有限：$N$ 增加4倍，误差减半）
2. **方差缩减技术**（下一节详细讲解）
3. **准随机序列**（低差异序列）

#### Python验证收敛速度

```python
"""
蒙特卡洛收敛速度验证
估计圆周率pi作为经典示例
"""
import numpy as np
import matplotlib.pyplot as plt

def mc_estimate_pi(N):
    """蒙特卡洛方法估计pi"""
    x = np.random.uniform(-1, 1, N)
    y = np.random.uniform(-1, 1, N)
    inside = (x**2 + y**2) <= 1
    pi_estimate = 4 * np.mean(inside)
    se = 4 * np.std(inside) / np.sqrt(N)
    return pi_estimate, se

# 不同N下的估计
N_values = np.unique(np.logspace(1, 6, 50).astype(int))
pi_estimates = []
pi_errors = []
pi_se = []

for N in N_values:
    pi_est, se = mc_estimate_pi(N)
    pi_estimates.append(pi_est)
    pi_errors.append(abs(pi_est - np.pi))
    pi_se.append(se)

# ==================== 可视化 ====================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. 估计值收敛
axes[0].plot(N_values, pi_estimates, 'b-', lw=1)
axes[0].axhline(y=np.pi, color='r', linestyle='--', label=f'$\\pi = {np.pi:.6f}$')
axes[0].set_xscale('log')
axes[0].set_xlabel('模拟次数 $N$'); axes[0].set_ylabel('$\\pi$ 估计值')
axes[0].set_title('蒙特卡洛估计pi的收敛')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# 2. 误差 vs N
axes[1].loglog(N_values, pi_errors, 'bo-', ms=3, label='实际误差')
axes[1].loglog(N_values, pi_se, 'g-', lw=2, label='标准误差 $\\sigma/\\sqrt{N}$')
axes[1].loglog(N_values, 1/np.sqrt(N_values), 'r--', alpha=0.5, label='$O(1/\\sqrt{N})$')
axes[1].set_xlabel('$N$'); axes[1].set_ylabel('误差')
axes[1].set_title('误差收敛速度')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

# 3. 误差分布直方图
np.random.seed(42)
final_estimates = [mc_estimate_pi(10000)[0] for _ in range(1000)]
axes[2].hist(final_estimates, bins=50, density=True, alpha=0.7, color='steelblue')
axes[2].axvline(np.pi, color='r', linestyle='--', lw=2, label='$\\pi$')
axes[2].set_xlabel('$\\pi$ 估计值'); axes[2].set_ylabel('频率')
axes[2].set_title('1000次独立估计的分布（N=10000）')
axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('mc_convergence.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"pi = {np.pi:.10f}")
for N in [100, 1000, 10000, 100000, 1000000]:
    est, se = mc_estimate_pi(N)
    print(f"N={N:>7d}: 估计={est:.6f}, SE={se:.6f}, 误差={abs(est-np.pi):.6f}")
```

### 4.1.5 练习题

**练习4.1.1** 使用蒙特卡洛方法估计积分 $\int_0^1 e^{-x^2} dx$，与解析解对比。

**练习4.1.2** 证明蒙特卡洛估计的标准误差为 $\sigma/\sqrt{N}$，并解释为什么增加4倍模拟次数只能将误差减半。

**练习4.1.3** 编写代码验证中心极限定理：对均匀分布 $U(0,1)$ 的样本均值进行1000次实验，绘制其分布并与正态分布对比。

**练习4.1.4** 讨论蒙特卡洛方法在定价路径依赖期权（如亚式期权）时相比FDM的优势。

**练习4.1.5** 使用蒙特卡洛方法估计三维球体的体积（$V = \frac{4}{3}\pi r^3$），验证收敛速度。

### 4.1.6 练习题参考答案

**答案4.1.1**

```python
"""MC估计积分"""
import numpy as np
from scipy.integrate import quad
exact, _ = quad(lambda x: np.exp(-x**2), 0, 1)
print(f"解析解: {exact:.10f}")
for N in [1000, 10000, 100000, 1000000]:
    x = np.random.uniform(0, 1, N)
    est = np.mean(np.exp(-x**2))
    se = np.std(np.exp(-x**2)) / np.sqrt(N)
    print(f"N={N}: 估计={est:.6f}, SE={se:.6f}, 误差={abs(est-exact):.6f}")
```

**答案4.1.2**

$\text{Var}(\bar{X}_N) = \text{Var}(\frac{1}{N}\sum X_i) = \frac{1}{N^2}\sum \text{Var}(X_i) = \frac{\sigma^2}{N}$

因此 $\text{SE} = \sqrt{\text{Var}(\bar{X}_N)} = \sigma/\sqrt{N}$。要使误差减半，需要 $\sigma/\sqrt{N_2} = \sigma/(2\sqrt{N_1})$，即 $N_2 = 4N_1$。

**答案4.1.3**

```python
"""验证中心极限定理"""
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)
means = [np.mean(np.random.uniform(0, 1, 30)) for _ in range(1000)]
plt.hist(means, bins=40, density=True, alpha=0.7, label='样本均值分布')
x = np.linspace(0.35, 0.65, 100)
plt.plot(x, 1/np.sqrt(2*np.pi/30/12)*np.exp(-0.5*(x-0.5)**2/(1/12/30)), 'r-', lw=2, label='正态近似')
plt.xlabel('均值'); plt.ylabel('密度'); plt.legend(); plt.title('CLT验证'); plt.show()
```

**答案4.1.4**

蒙特卡洛方法天然适合路径依赖期权，因为：
1. 每条模拟路径自然给出完整的资产价格轨迹
2. 可以直接在路径上计算路径依赖量（如平均值、最大值）
3. 计算量与路径依赖的复杂度关系不大
4. FDM处理路径依赖需要增加额外的维度，计算量指数增长

**答案4.1.5**

```python
"""MC估计三维球体体积"""
import numpy as np
for N in [1000, 10000, 100000, 1000000]:
    x = np.random.uniform(-1, 1, N)
    y = np.random.uniform(-1, 1, N)
    z = np.random.uniform(-1, 1, N)
    inside = (x**2 + y**2 + z**2) <= 1
    vol = 8 * np.mean(inside)  # 立方体体积为8
    print(f"N={N}: V={vol:.6f}, 精确={4/3*np.pi:.6f}, 误差={abs(vol-4/3*np.pi):.6f}")
```

---

## 4.2 随机数生成

### 4.2.1 伪随机数生成器

**伪随机数生成器（PRNG）** 是确定性算法，产生看似随机的数列。给定相同的种子（seed），产生相同的序列。

**线性同余生成器（LCG）：**

$$x_{n+1} = (a \cdot x_n + c) \mod m$$

参数选择影响序列质量。Python的`random`模块使用Mersenne Twister算法。

```python
"""
伪随机数生成器对比
"""
import numpy as np

# 设置种子确保可重复性
np.random.seed(42)

# 生成均匀分布 U(0,1)
uniform_samples = np.random.uniform(0, 1, 10)
print("均匀分布样本:", uniform_samples)

# 生成标准正态分布 N(0,1)
normal_samples = np.random.standard_normal(10)
print("正态分布样本:", normal_samples)
```

### 4.2.2 逆变换法生成任意分布

**逆变换法（Inverse Transform Method）** 是从均匀分布生成任意连续分布的最基本方法。

**定理：** 设 $U \sim U(0,1)$，$F$ 是某个连续分布的CDF（严格单调递增），则 $X = F^{-1}(U)$ 服从该分布。

**证明：**

$$P(X \leq x) = P(F^{-1}(U) \leq x) = P(U \leq F(x)) = F(x)$$

**示例：指数分布**

指数分布的CDF为 $F(x) = 1 - e^{-\lambda x}$，逆函数为 $F^{-1}(u) = -\frac{1}{\lambda}\ln(1-u)$。

```python
"""
逆变换法生成指数分布
"""
import numpy as np
import matplotlib.pyplot as plt

def exp_inverse_transform(lam, N):
    """逆变换法生成指数分布"""
    U = np.random.uniform(0, 1, N)
    X = -np.log(1 - U) / lam
    return X

# 生成样本
np.random.seed(42)
samples = exp_inverse_transform(2.0, 10000)

# 与numpy内置对比
builtin = np.random.exponential(1/2.0, 10000)

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(samples, bins=50, density=True, alpha=0.7, label='逆变换法')
x = np.linspace(0, 4, 100)
axes[0].plot(x, 2*np.exp(-2*x), 'r-', lw=2, label='理论PDF')
axes[0].set_xlabel('x'); axes[0].set_ylabel('密度')
axes[0].set_title('逆变换法 vs 理论PDF'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].hist(samples, bins=50, density=True, cumulative=True, alpha=0.7, label='逆变换法CDF')
axes[1].plot(x, 1-np.exp(-2*x), 'r-', lw=2, label='理论CDF')
axes[1].set_xlabel('x'); axes[1].set_ylabel('累积概率')
axes[1].set_title('CDF验证'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('inverse_transform.png', dpi=150); plt.show()
```

### 4.2.3 Box-Muller方法生成正态分布

**Box-Muller变换**是从均匀分布生成正态分布的高效方法。

**方法：** 设 $U_1, U_2 \sim U(0,1)$ 独立，则：

$$Z_1 = \sqrt{-2\ln U_1} \cos(2\pi U_2)$$

$$Z_2 = \sqrt{-2\ln U_1} \sin(2\pi U_2)$$

$Z_1, Z_2 \sim \mathcal{N}(0,1)$ 独立。

**推导：**

使用极坐标变换。设 $(Z_1, Z_2)$ 服从标准二维正态分布，转换为极坐标 $(R, \Theta)$：

$$R^2 = Z_1^2 + Z_2^2 \sim \chi^2(2) = \text{Exp}(1/2)$$

$$\Theta \sim U(0, 2\pi)$$

因此 $R = \sqrt{-2\ln U_1}$，$\Theta = 2\pi U_2$。

```python
"""
Box-Muller方法生成正态分布
"""
import numpy as np
import matplotlib.pyplot as plt

def box_muller(N):
    """Box-Muller方法生成标准正态分布"""
    U1 = np.random.uniform(0, 1, N//2 + 1)
    U2 = np.random.uniform(0, 1, N//2 + 1)
    R = np.sqrt(-2 * np.log(U1))
    Theta = 2 * np.pi * U2
    Z1 = R * np.cos(Theta)
    Z2 = R * np.sin(Theta)
    return np.concatenate([Z1, Z2])[:N]

np.random.seed(42)
N = 100000
bm_samples = box_muller(N)
np_samples = np.random.standard_normal(N)

# 对比
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(bm_samples, bins=80, density=True, alpha=0.6, label='Box-Muller')
x = np.linspace(-4, 4, 200)
axes[0].plot(x, np.exp(-x**2/2)/np.sqrt(2*np.pi), 'r-', lw=2, label='N(0,1) PDF')
axes[0].set_title('Box-Muller vs 理论'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

# QQ图
from scipy.stats import probplot
probplot(bm_samples, dist="norm", plot=axes[1])
axes[1].set_title('QQ图')

# 效率对比
import time
for name, func in [('Box-Muller', box_muller), ('numpy', np.random.standard_normal)]:
    t0 = time.time()
    for _ in range(100):
        func(100000)
    print(f"{name}: {(time.time()-t0)*10:.2f}ms/100k样本")

axes[2].bar(['Box-Muller', 'numpy'], [1.0, 0.3], color=['steelblue', 'coral'])
axes[2].set_ylabel('相对时间'); axes[2].set_title('生成效率对比')
plt.tight_layout(); plt.savefig('box_muller.png', dpi=150); plt.show()
```

### 4.2.4 接受-拒绝法

**接受-拒绝法（Accept-Reject Method）** 用于生成复杂分布的随机数。

**算法：**
1. 选择一个容易采样的建议分布 $g(x)$，使得 $f(x) \leq c \cdot g(x)$ 对所有 $x$
2. 从 $g(x)$ 采样 $Y$
3. 从 $U(0,1)$ 采样 $U$
4. 如果 $U \leq f(Y)/(c \cdot g(Y))$，接受 $Y$；否则拒绝，回到步骤2

**接受概率：** $P(\text{accept}) = 1/c$

```python
"""
接受-拒绝法生成Beta分布
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist

def accept_reject_beta(alpha, beta_param, N):
    """接受-拒绝法生成Beta(alpha, beta)分布"""
    # 建议分布：均匀分布 U(0,1)
    # f(x) <= c * g(x) = c * 1, 其中 c = max f(x)
    x_grid = np.linspace(0.001, 0.999, 1000)
    c = np.max(beta_dist.pdf(x_grid, alpha, beta_param))

    samples = []
    while len(samples) < N:
        Y = np.random.uniform(0, 1, N * 2)  # 批量生成
        U = np.random.uniform(0, 1, N * 2)
        accept = U <= beta_dist.pdf(Y, alpha, beta_param) / c
        samples.extend(Y[accept].tolist())
    return np.array(samples[:N])

np.random.seed(42)
samples = accept_reject_beta(2, 5, 10000)

plt.hist(samples, bins=50, density=True, alpha=0.7, label='接受-拒绝法')
x = np.linspace(0, 1, 100)
plt.plot(x, beta_dist.pdf(x, 2, 5), 'r-', lw=2, label='Beta(2,5) PDF')
plt.xlabel('x'); plt.ylabel('密度'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('接受-拒绝法生成Beta分布'); plt.show()
```

### 4.2.5 准随机序列（Sobol序列、Halton序列）

**准随机序列（Quasi-Random Sequences）** 也称为**低差异序列（Low-Discrepancy Sequences）**，其设计目的是在单位超立方体中更均匀地分布，从而加速蒙特卡洛收敛。

**差异（Discrepancy）：** 衡量点集在空间中分布的均匀程度。差异越小，积分估计越精确。

**准蒙特卡洛（Quasi-Monte Carlo, QMC）的收敛速度：** $O((\ln N)^d / N)$，远快于标准MC的 $O(1/\sqrt{N})$。

#### Halton序列

Halton序列基于不同基数的数字反转：

```python
"""
Halton序列实现
"""
import numpy as np

def halton_sequence(base, n):
    """生成Halton序列的第n个元素"""
    result = 0.0
    f = 1.0 / base
    i = n
    while i > 0:
        result += f * (i % base)
        i = i // base
        f /= base
    return result

def halton_samples(dim, N):
    """生成d维Halton序列的前N个点"""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    samples = np.zeros((N, dim))
    for d in range(dim):
        for i in range(N):
            samples[i, d] = halton_sequence(primes[d], i+1)
    return samples

# 生成2D Halton序列
samples = halton_samples(2, 500)

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.6)
axes[0].set_title('Halton序列（2D, 500点）')
axes[0].set_xlabel('$x_1$'); axes[0].set_ylabel('$x_2$')
axes[0].grid(True, alpha=0.3)

# 对比伪随机
np.random.seed(42)
pseudo = np.random.uniform(0, 1, (500, 2))
axes[1].scatter(pseudo[:, 0], pseudo[:, 1], s=5, alpha=0.6, color='coral')
axes[1].set_title('伪随机序列（2D, 500点）')
axes[1].set_xlabel('$x_1$'); axes[1].set_ylabel('$x_2$')
axes[1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('halton_vs_pseudo.png', dpi=150); plt.show()
```

#### Sobol序列

Sobol序列是更先进的准随机序列，基于有限域上的多项式运算。Python中可以使用`scipy.stats.qmc`：

```python
"""
Sobol序列用于期权定价
"""
import numpy as np
from scipy.stats import qmc
from scipy.stats import norm

def mc_call_sobol(S0, K, T, r, sigma, N):
    """使用Sobol序列的准蒙特卡洛定价"""
    sampler = qmc.Sobol(d=1, scramble=True)
    U = sampler.random(N)
    # 将均匀分布转换为正态分布
    Z = norm.ppf(U)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(S_T - K, 0)
    return np.exp(-r*T) * np.mean(payoffs)

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print("伪随机MC vs 准随机MC (Sobol):")
print(f"{'N':<10} {'伪随机误差':<15} {'Sobol误差':<15}")
for N in [256, 512, 1024, 2048, 4096, 8192]:
    # 伪随机MC
    Z = np.random.standard_normal(N)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    mc_price = np.exp(-r*T) * np.mean(np.maximum(S_T - K, 0))
    mc_err = abs(mc_price - bs_price)

    # Sobol MC
    sobol_price = mc_call_sobol(S0, K, T, r, sigma, N)
    sobol_err = abs(sobol_price - bs_price)

    print(f"{N:<10} {mc_err:<15.6f} {sobol_err:<15.6f}")
```

### 4.2.6 Python实现各种随机数生成方法

```python
"""
综合随机数生成方法对比
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, qmc

np.random.seed(42)
N = 5000

# 1. 均匀分布
uniform = np.random.uniform(0, 1, N)

# 2. 正态分布（Box-Muller）
def box_muller(N):
    U1 = np.random.uniform(0, 1, N//2+1)
    U2 = np.random.uniform(0, 1, N//2+1)
    Z1 = np.sqrt(-2*np.log(U1)) * np.cos(2*np.pi*U2)
    Z2 = np.sqrt(-2*np.log(U1)) * np.sin(2*np.pi*U2)
    return np.concatenate([Z1, Z2])[:N]

normal_bm = box_muller(N)

# 3. 逆变换法生成正态分布
U = np.random.uniform(0, 1, N)
normal_inv = norm.ppf(U)

# 4. Sobol序列
sampler = qmc.Sobol(d=1, scramble=True)
U_sobol = sampler.random(N)
normal_sobol = norm.ppf(U_sobol)

# 可视化
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes[0, 0].hist(normal_bm, bins=50, density=True, alpha=0.7)
axes[0, 0].set_title('Box-Muller正态分布')
axes[0, 1].hist(normal_inv, bins=50, density=True, alpha=0.7)
axes[0, 1].set_title('逆变换法正态分布')
axes[1, 0].hist(normal_sobol, bins=50, density=True, alpha=0.7)
axes[1, 0].set_title('Sobol+逆变换正态分布')
axes[1, 1].hist(np.random.standard_normal(N), bins=50, density=True, alpha=0.7)
axes[1, 1].set_title('numpy标准正态分布')

for ax in axes.flat:
    x = np.linspace(-4, 4, 100)
    ax.plot(x, np.exp(-x**2/2)/np.sqrt(2*np.pi), 'r-', lw=2)
    ax.grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('random_number_methods.png', dpi=150); plt.show()
```

### 4.2.7 练习题

**练习4.2.1** 使用逆变换法生成对数正态分布 $X = e^{\mu + \sigma Z}$，验证其PDF。

**练习4.2.2** 实现Polar方法（Box-Muller的改进版），避免计算三角函数。

**练习4.2.3** 使用Halton序列和Sobol序列分别估计二维积分 $\int_0^1 \int_0^1 e^{-(x+y)} dx dy$，对比收敛速度。

**练习4.2.4** 实现接受-拒绝法生成标准正态分布（使用指数分布作为建议分布）。

**练习4.2.5** 讨论准随机序列在高维（>20维）问题中的局限性。

### 4.2.8 练习题参考答案

**答案4.2.1**

```python
"""逆变换法生成对数正态分布"""
import numpy as np
from scipy.stats import lognorm
mu, sig = 0, 0.5
# 对数正态的CDF逆函数：F^{-1}(u) = exp(mu + sigma * Phi^{-1}(u))
U = np.random.uniform(0, 1, 10000)
X = np.exp(mu + sig * norm.ppf(U))
# 验证
print(f"样本均值: {np.mean(X):.4f}, 理论: {np.exp(mu+sig**2/2):.4f}")
print(f"样本方差: {np.var(X):.4f}, 理论: {(np.exp(sig**2)-1)*np.exp(2*mu+sig**2):.4f}")
```

**答案4.2.2**

```python
"""Polar方法（Marsaglia）"""
import numpy as np
def polar_method(N):
    samples = []
    while len(samples) < N:
        U1, U2 = np.random.uniform(-1, 1, N), np.random.uniform(-1, 1, N)
        S = U1**2 + U2**2
        mask = (S > 0) & (S < 1)
        S_valid = S[mask]; U1_valid = U1[mask]; U2_valid = U2[mask]
        factor = np.sqrt(-2 * np.log(S_valid) / S_valid)
        samples.extend((U1_valid * factor).tolist())
        samples.extend((U2_valid * factor).tolist())
    return np.array(samples[:N])
```

**答案4.2.3**

```python
"""Halton vs Sobol估计二维积分"""
import numpy as np
exact = (1 - np.exp(-1))**2  # = (1-e^{-1})^2
print(f"精确值: {exact:.10f}")
for N in [100, 500, 1000, 5000, 10000]:
    # Halton
    h = halton_samples(2, N)
    h_est = np.mean(np.exp(-(h[:, 0] + h[:, 1])))
    # Sobol
    sampler = qmc.Sobol(d=2, scramble=True)
    s = sampler.random(N)
    s_est = np.mean(np.exp(-(s[:, 0] + s[:, 1])))
    # 伪随机
    p = np.random.uniform(0, 1, (N, 2))
    p_est = np.mean(np.exp(-(p[:, 0] + p[:, 1])))
    print(f"N={N:5d}: 伪随机={abs(p_est-exact):.2e}, Halton={abs(h_est-exact):.2e}, Sobol={abs(s_est-exact):.2e}")
```

**答案4.2.4**

```python
"""接受-拒绝法生成正态分布（使用双指数分布作为建议分布）"""
import numpy as np
def accept_reject_normal(N):
    c = np.sqrt(2*np.e/np.pi)  # 最优常数
    samples = []
    while len(samples) < N:
        Y = np.random.laplace(0, 1, N*2)
        U = np.random.uniform(0, 1, N*2)
        accept = U <= np.exp(-0.5*(np.abs(Y)-1)**2)
        samples.extend(Y[accept].tolist())
    return np.array(samples[:N])
```

**答案4.2.5**

准随机序列在高维问题中存在局限性：
1. 差异界为 $O((\ln N)^d / N)$，当 $d$ 很大时 $(\ln N)^d$ 增长极快
2. 实际上，当 $d > 20$ 时，QMC的优势可能消失
3. 解决方案：使用**随机化准蒙特卡洛（RQMC）**，结合QMC的均匀性和MC的随机性

---

## 4.3 路径模拟

### 4.3.1 Euler-Maruyama离散化方案

**Euler-Maruyama方法**是最基本的SDE离散化方案，是常微分方程Euler方法在随机微分方程上的推广。

对于SDE：

$$dS_t = \mu(S_t, t) dt + \sigma(S_t, t) dW_t$$

Euler-Maruyama离散化：

$$S_{t+\Delta t} = S_t + \mu(S_t, t) \Delta t + \sigma(S_t, t) \sqrt{\Delta t} \cdot Z$$

其中 $Z \sim \mathcal{N}(0, 1)$。

**对于几何布朗运动（GBM）：**

$$dS = \mu S \, dt + \sigma S \, dW_t$$

Euler-Maruyama方案：

$$S_{n+1} = S_n + \mu S_n \Delta t + \sigma S_n \sqrt{\Delta t} \cdot Z_n$$

或等价地：

$$S_{n+1} = S_n \left(1 + \mu \Delta t + \sigma \sqrt{\Delta t} \cdot Z_n\right)$$

**精度：** 强收敛阶 $O(\sqrt{\Delta t})$，弱收敛阶 $O(\Delta t)$。

**注意：** 对于GBM，更精确的离散化是**对数Euler方案**（exact simulation）：

$$S_{n+1} = S_n \exp\left((\mu - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t} \cdot Z_n\right)$$

这在每个时间步都是精确的（不是近似），因为GBM的解是解析的。

### 4.3.2 Milstein方法（更高精度）

**Milstein方法**在Euler-Maruyama基础上增加了伊藤项的修正：

$$S_{n+1} = S_n + \mu \Delta t + \sigma \sqrt{\Delta t} Z_n + \frac{1}{2}\sigma \sigma' (\Delta W_n^2 - \Delta t)$$

其中 $\sigma' = \frac{\partial \sigma}{\partial S}$。

**对于GBM：** $\sigma(S,t) = \sigma S$，$\sigma' = \sigma$：

$$S_{n+1} = S_n + \mu S_n \Delta t + \sigma S_n \sqrt{\Delta t} Z_n + \frac{1}{2}\sigma^2 S_n (Z_n^2 - 1)\Delta t$$

**精度：** 强收敛阶 $O(\Delta t)$（比Euler-Maruyama高一阶）。

### 4.3.3 几何布朗运动路径模拟

```python
"""
几何布朗运动路径模拟
"""
import numpy as np
import matplotlib.pyplot as plt

def simulate_gbm_paths(S0, mu, sigma, T, N_steps, N_paths, scheme='exact'):
    """
    模拟GBM路径
    S0: 初始价格
    mu: 漂移率
    sigma: 波动率
    T: 总时间
    N_steps: 时间步数
    N_paths: 路径数
    scheme: 'exact', 'euler', 'milstein'
    """
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0

    if scheme == 'exact':
        # 精确离散化
        for i in range(N_steps):
            Z = np.random.standard_normal(N_paths)
            S[:, i+1] = S[:, i] * np.exp((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

    elif scheme == 'euler':
        # Euler-Maruyama
        for i in range(N_steps):
            Z = np.random.standard_normal(N_paths)
            S[:, i+1] = S[:, i] * (1 + mu*dt + sigma*np.sqrt(dt)*Z)

    elif scheme == 'milstein':
        # Milstein
        for i in range(N_steps):
            Z = np.random.standard_normal(N_paths)
            S[:, i+1] = S[:, i] + mu*S[:, i]*dt + sigma*S[:, i]*np.sqrt(dt)*Z \
                        + 0.5*sigma**2*S[:, i]*(Z**2 - 1)*dt

    return S

# ==================== 参数设置 ====================
S0 = 100; mu = 0.1; sigma = 0.3; T = 1.0
N_steps = 252; N_paths = 10

np.random.seed(42)
paths = simulate_gbm_paths(S0, mu, sigma, T, N_steps, N_paths, 'exact')
t = np.linspace(0, T, N_steps + 1)

# ==================== 可视化 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. 路径图
for i in range(min(10, N_paths)):
    axes[0, 0].plot(t, paths[i], alpha=0.6, lw=1)
axes[0, 0].set_xlabel('时间（年）'); axes[0, 0].set_ylabel('价格 $S_t$')
axes[0, 0].set_title(f'GBM路径模拟 ({N_paths}条路径)')
axes[0, 0].grid(True, alpha=0.3)

# 2. 终端价格分布
S_T = paths[:, -1]
axes[0, 1].hist(S_T, bins=30, density=True, alpha=0.7, color='steelblue')
S_range = np.linspace(S_T.min(), S_T.max(), 100)
log_mean = np.log(S0) + (mu - 0.5*sigma**2)*T
log_std = sigma*np.sqrt(T)
pdf = lognorm.pdf(S_range, s=log_std, scale=np.exp(log_mean))
axes[0, 1].plot(S_range, pdf, 'r-', lw=2, label='对数正态PDF')
axes[0, 1].set_xlabel('$S_T$'); axes[0, 1].set_ylabel('密度')
axes[0, 1].set_title('终端价格分布'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

# 3. 三种离散化方案对比
N_paths_large = 10000
np.random.seed(42)
paths_exact = simulate_gbm_paths(S0, mu, sigma, T, N_steps, N_paths_large, 'exact')
paths_euler = simulate_gbm_paths(S0, mu, sigma, T, N_steps, N_paths_large, 'euler')
paths_milstein = simulate_gbm_paths(S0, mu, sigma, T, N_steps, N_paths_large, 'milstein')

exact_mean = np.mean(paths_exact[:, -1])
euler_mean = np.mean(paths_euler[:, -1])
milstein_mean = np.mean(paths_milstein[:, -1])
print(f"精确方案终端均值: {exact_mean:.4f}")
print(f"Euler终端均值:    {euler_mean:.4f}")
print(f"Milstein终端均值:  {milstein_mean:.4f}")
print(f"理论期望:         {S0*np.exp(mu*T):.4f}")

# 4. 不同时间步数的精度
steps_list = [10, 20, 50, 100, 252, 500, 1000]
euler_errors = []
milstein_errors = []
for ns in steps_list:
    np.random.seed(42)
    pe = simulate_gbm_paths(S0, mu, sigma, T, ns, 10000, 'euler')
    pm = simulate_gbm_paths(S0, mu, sigma, T, ns, 10000, 'milstein')
    euler_errors.append(abs(np.mean(pe[:, -1]) - S0*np.exp(mu*T)))
    milstein_errors.append(abs(np.mean(pm[:, -1]) - S0*np.exp(mu*T)))

axes[1, 1].loglog([T/s for s in steps_list], euler_errors, 'o-', label='Euler')
axes[1, 1].loglog([T/s for s in steps_list], milstein_errors, 's-', label='Milstein')
axes[1, 1].loglog([T/s for s in steps_list], [T/s for s in steps_list], 'k--', alpha=0.3, label='$O(\\Delta t)$')
axes[1, 1].loglog([T/s for s in steps_list], [(T/s)**2 for s in steps_list], 'k:', alpha=0.3, label='$O(\\Delta t^2)$')
axes[1, 1].set_xlabel('$\\Delta t$'); axes[1, 1].set_ylabel('终端均值误差')
axes[1, 1].set_title('离散化精度对比'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('gbm_simulation.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 4.3.4 练习题

**练习4.3.1** 模拟100条GBM路径，计算并绘制路径上每个时间点的经验均值和标准差带。

**练习4.3.2** 实现Ornstein-Uhlenbeck过程的Euler-Maruyama模拟：$dX = \theta(\mu - X)dt + \sigma dW$。

**练习4.3.3** 比较Euler-Maruyama和Milstein方法在模拟Heston模型时的精度差异。

**练习4.3.4** 实现跳跃扩散模型（Merton Jump-Diffusion）的路径模拟。

**练习4.3.5** 使用不同随机数种子运行路径模拟，讨论种子对结果的影响。

### 4.3.5 练习题参考答案

**答案4.3.1**

```python
"""GBM路径统计"""
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)
S0, mu, sigma, T = 100, 0.1, 0.3, 1.0
N_steps, N_paths = 252, 1000
dt = T / N_steps
S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
for i in range(N_steps):
    Z = np.random.standard_normal(N_paths)
    S[:, i+1] = S[:, i] * np.exp((mu-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

mean_path = np.mean(S, axis=0)
std_path = np.std(S, axis=0)
t = np.linspace(0, T, N_steps+1)
plt.plot(t, mean_path, 'b-', lw=2, label='均值')
plt.fill_between(t, mean_path-2*std_path, mean_path+2*std_path, alpha=0.2, label='2 sigma带')
plt.xlabel('时间'); plt.ylabel('价格'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('GBM路径统计'); plt.show()
```

**答案4.3.2**

```python
"""Ornstein-Uhlenbeck过程模拟"""
import numpy as np
import matplotlib.pyplot as plt
def simulate_ou(X0, theta, mu, sigma, T, N_steps, N_paths):
    dt = T / N_steps
    X = np.zeros((N_paths, N_steps+1)); X[:, 0] = X0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        X[:, i+1] = X[:, i] + theta*(mu - X[:, i])*dt + sigma*np.sqrt(dt)*Z
    return X

np.random.seed(42)
X = simulate_ou(0, 1.0, 0, 0.5, 1.0, 252, 10)
t = np.linspace(0, 1, 253)
for i in range(10): plt.plot(t, X[i], alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--', label='长期均值')
plt.xlabel('时间'); plt.ylabel('$X_t$'); plt.legend(); plt.grid(True, alpha=0.3)
plt.title('OU过程路径'); plt.show()
```

**答案4.3.3**

```python
"""Heston模型模拟"""
import numpy as np
def simulate_heston(S0, v0, kappa, theta_v, sigma_v, rho, r, T, N_steps, N_paths):
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    v = np.zeros((N_paths, N_steps+1)); v[:, 0] = v0
    for i in range(N_steps):
        Z1 = np.random.standard_normal(N_paths)
        Z2 = np.random.standard_normal(N_paths)
        Z_v = Z1
        Z_s = rho * Z1 + np.sqrt(1-rho**2) * Z2
        v[:, i+1] = np.maximum(v[:, i] + kappa*(theta_v - v[:, i])*dt + \
                                  sigma_v*np.sqrt(v[:, i]*dt)*Z_v, 0)
        S[:, i+1] = S[:, i] * np.exp((r - 0.5*v[:, i])*dt + np.sqrt(v[:, i]*dt)*Z_s)
    return S, v
```

**答案4.3.4**

```python
"""Merton跳跃扩散模型"""
import numpy as np
def simulate_merton(S0, mu, sigma, lam, mu_j, sigma_j, T, N_steps, N_paths):
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        N_jumps = np.random.poisson(lam * dt, N_paths)
        J = np.array([np.sum(np.random.normal(mu_j, sigma_j, nj)) if nj > 0 else 0 for nj in N_jumps])
        S[:, i+1] = S[:, i] * np.exp((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z + J)
    return S
```

**答案4.3.5**

种子决定了伪随机数生成器的初始状态。相同种子产生相同的随机数序列，确保结果可重复。不同种子产生不同的序列，但统计性质（均值、方差等）应相同。在科学计算中，设置种子是确保实验可重复性的标准做法。

---

## 4.4 蒙特卡洛期权定价

### 4.4.1 欧式期权MC定价

基于Feynman-Kac定理，欧式期权价格为：

$$C = e^{-rT} \mathbb{E}^Q[\max(S_T - K, 0)]$$

在风险中性测度下，$S_T$ 服从：

$$S_T = S_0 \exp\left(\left(r - \frac{1}{2}\sigma^2\right)T + \sigma\sqrt{T} Z\right), \quad Z \sim \mathcal{N}(0,1)$$

```python
"""
欧式期权蒙特卡洛定价（完整实现）
"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def mc_european_call(S0, K, T, r, sigma, N_paths=100000, seed=None):
    """
    蒙特卡洛方法定价欧式看涨期权
    """
    if seed is not None:
        np.random.seed(seed)

    Z = np.random.standard_normal(N_paths)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(S_T - K, 0)
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)

    return price, se, S_T, payoffs

def mc_european_put(S0, K, T, r, sigma, N_paths=100000, seed=None):
    """蒙特卡洛方法定价欧式看跌期权"""
    if seed is not None:
        np.random.seed(seed)
    Z = np.random.standard_normal(N_paths)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(K - S_T, 0)
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)
    return price, se

# ==================== 运行 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_call = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
bs_put = K * np.exp(-r*T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

mc_c, se_c, S_T, payoffs = mc_european_call(S0, K, T, r, sigma)
mc_p, se_p = mc_european_put(S0, K, T, r, sigma)

print("=" * 60)
print("欧式期权蒙特卡洛定价结果")
print("=" * 60)
print(f"看涨期权: MC={mc_c:.6f} +/- {se_c:.6f}, BS={bs_call:.6f}")
print(f"看跌期权: MC={mc_p:.6f} +/- {se_p:.6f}, BS={bs_put:.6f}")
print(f"Put-Call Parity: C-P={mc_c-mc_p:.6f}, S-Ke^{{-rT}}={S0-K*np.exp(-r*T):.6f}")

# ==================== 收敛性分析 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. 不同N下的价格收敛
N_list = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]
prices = []
ses = []
for N in N_list:
    p, se = mc_european_call(S0, K, T, r, sigma, N)
    prices.append(p); ses.append(se)

axes[0, 0].errorbar(N_list, prices, yerr=1.96*np.array(ses), fmt='o-', ms=4, capsize=3, label='MC估计')
axes[0, 0].axhline(y=bs_call, color='r', linestyle='--', lw=2, label='BS解析解')
axes[0, 0].set_xscale('log')
axes[0, 0].set_xlabel('模拟次数 $N$'); axes[0, 0].set_ylabel('期权价格')
axes[0, 0].set_title('MC价格收敛'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

# 2. 误差 vs N
errors = [abs(p - bs_call) for p in prices]
axes[0, 1].loglog(N_list, errors, 'bo-', ms=4, label='实际误差')
axes[0, 1].loglog(N_list, ses, 'g-', lw=2, label='标准误差')
axes[0, 1].loglog(N_list, [1/np.sqrt(n) for n in N_list], 'r--', alpha=0.5, label='$O(1/\\sqrt{N})$')
axes[0, 1].set_xlabel('$N$'); axes[0, 1].set_ylabel('误差')
axes[0, 1].set_title('误差收敛速度'); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

# 3. 终端价格和收益分布
axes[1, 0].hist(S_T, bins=80, density=True, alpha=0.6, color='steelblue', label='$S_T$')
axes[1, 0].hist(payoffs[payoffs > 0], bins=80, density=True, alpha=0.6, color='coral', label='正收益')
axes[1, 0].axvline(K, color='k', linestyle='--', label=f'K={K}')
axes[1, 0].set_xlabel('$S_T$'); axes[1, 0].set_ylabel('密度')
axes[1, 0].set_title('终端价格与收益分布'); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

# 4. 不同moneyness下的价格
moneyness = np.linspace(0.7, 1.3, 20)
mc_prices = [mc_european_call(m*K, K, T, r, sigma, 50000)[0] for m in moneyness]
bs_prices = [m*K*norm.cdf((np.log(m)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T)))
             - K*np.exp(-r*T)*norm.cdf((np.log(m)+(r-0.5*sigma**2)*T)/(sigma*np.sqrt(T)))
             for m in moneyness]
axes[1, 1].plot(moneyness, mc_prices, 'bo', ms=4, label='MC')
axes[1, 1].plot(moneyness, bs_prices, 'r-', lw=2, label='BS')
axes[1, 1].set_xlabel('Moneyness $S_0/K$'); axes[1, 1].set_ylabel('看涨价格')
axes[1, 1].set_title('不同moneyness下的价格'); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('mc_european_option.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 4.4.2 路径依赖期权：亚式期权（Asian Option）

**亚式期权**的收益依赖于标的资产在到期前一段时间内的平均价格。

**算术平均亚式看涨期权：**

$$C_{\text{Asian}} = e^{-rT} \mathbb{E}\left[\max\left(\frac{1}{M}\sum_{i=1}^{M} S_{t_i} - K, 0\right)\right]$$

**注意：** 算术平均亚式期权没有解析解（对数正态变量的算术平均不是对数正态的），蒙特卡洛方法是主要定价工具。

```python
"""
亚式期权蒙特卡洛定价
"""
import numpy as np
import matplotlib.pyplot as plt

def mc_asian_call(S0, K, T, r, sigma, N_paths=100000, N_steps=252, averaging='arithmetic'):
    """
    蒙特卡洛方法定价亚式看涨期权
    averaging: 'arithmetic' 或 'geometric'
    """
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0

    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

    if averaging == 'arithmetic':
        avg_price = np.mean(S[:, 1:], axis=1)  # 算术平均
    else:
        avg_price = np.exp(np.mean(np.log(S[:, 1:]), axis=1))  # 几何平均

    payoffs = np.maximum(avg_price - K, 0)
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)
    return price, se

# ==================== 运行 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

arith_price, arith_se = mc_asian_call(S0, K, T, r, sigma, 100000, 252, 'arithmetic')
geom_price, geom_se = mc_asian_call(S0, K, T, r, sigma, 100000, 252, 'geometric')

# 几何平均亚式期权有解析解
def geometric_asian_call(S0, K, T, r, sigma, N_steps=252):
    dt = T / N_steps
    # 调整后的波动率和漂移率
    sigma_a = sigma * np.sqrt((N_steps+1)*(2*N_steps+1)/(6*N_steps**2))
    mu_a = (r - 0.5*sigma**2) * (N_steps+1)/(2*N_steps) + 0.5*sigma_a**2
    d1 = (np.log(S0/K) + (mu_a + 0.5*sigma_a**2)*T) / (sigma_a*np.sqrt(T))
    d2 = d1 - sigma_a*np.sqrt(T)
    return S0*np.exp(mu_a*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

from scipy.stats import norm
geom_exact = geometric_asian_call(S0, K, T, r, sigma)

print("=" * 60)
print("亚式期权蒙特卡洛定价结果")
print("=" * 60)
print(f"算术平均亚式: {arith_price:.6f} +/- {arith_se:.6f}")
print(f"几何平均亚式: {geom_price:.6f} +/- {geom_se:.6f}")
print(f"几何平均解析: {geom_exact:.6f}")
print(f"欧式看涨(参考): {S0*norm.cdf(0.626657) - K*np.exp(-r*T)*norm.cdf(0.426657):.6f}")

# ==================== 不同观测频率的影响 ====================
print("\n观测频率对算术平均亚式价格的影响:")
for n_obs in [12, 52, 126, 252, 504, 1000]:
    p, se = mc_asian_call(S0, K, T, r, sigma, 50000, n_obs, 'arithmetic')
    print(f"  {n_obs:>4d}次观测: 价格={p:.6f} +/- {se:.6f}")
```

### 4.4.3 路径依赖期权：障碍期权（Barrier Option）

**障碍期权**的收益取决于标的资产价格是否触及某个障碍水平。

**敲出看涨期权（Up-and-Out Call）：**

$$C_{\text{KO}} = e^{-rT} \mathbb{E}\left[\max(S_T - K, 0) \cdot \mathbb{1}_{\max_{0 \leq t \leq T} S_t < H}\right]$$

如果 $S_t$ 在到期前触及障碍 $H$，期权失效（价值为零）。

```python
"""
障碍期权蒙特卡洛定价
"""
import numpy as np
from scipy.stats import norm

def mc_barrier_option(S0, K, T, r, sigma, H, barrier_type='up-out', option_type='call',
                      N_paths=100000, N_steps=252):
    """
    蒙特卡洛方法定价障碍期权
    barrier_type: 'up-out', 'up-in', 'down-out', 'down-in'
    """
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0

    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

    # 检查是否触及障碍
    S_max = np.max(S, axis=1)
    S_min = np.min(S, axis=1)

    # 到期收益
    if option_type == 'call':
        terminal_payoff = np.maximum(S[:, -1] - K, 0)
    else:
        terminal_payoff = np.maximum(K - S[:, -1], 0)

    # 障碍条件
    if barrier_type == 'up-out':
        knocked = S_max >= H
        payoffs = terminal_payoff * (~knocked)
    elif barrier_type == 'up-in':
        knocked = S_max >= H
        payoffs = terminal_payoff * knocked
    elif barrier_type == 'down-out':
        knocked = S_min <= H
        payoffs = terminal_payoff * (~knocked)
    elif barrier_type == 'down-in':
        knocked = S_min <= H
        payoffs = terminal_payoff * knocked

    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)
    return price, se

# ==================== 运行 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
H = 120  # 障碍水平

up_out_price, up_out_se = mc_barrier_option(S0, K, T, r, sigma, H, 'up-out', 'call')
up_in_price, up_in_se = mc_barrier_option(S0, K, T, r, sigma, H, 'up-in', 'call')
vanilla_price = S0*norm.cdf(0.626657) - K*np.exp(-r*T)*norm.cdf(0.426657)

print("=" * 60)
print("障碍期权蒙特卡洛定价结果")
print("=" * 60)
print(f"欧式看涨(参考): {vanilla_price:.6f}")
print(f"Up-and-Out Call: {up_out_price:.6f} +/- {up_out_se:.6f}")
print(f"Up-and-In Call:  {up_in_price:.6f} +/- {up_in_se:.6f}")
print(f"Out + In = {up_out_price + up_in_price:.6f} (应等于欧式)")
```

### 4.4.4 回望期权（Lookback Option）

**回望期权**的收益依赖于到期前标的资产价格的最大值或最小值。

**浮动执行价回望看涨期权：**

$$C_{\text{LB}} = e^{-rT} \mathbb{E}\left[S_T - \min_{0 \leq t \leq T} S_t\right]$$

```python
"""
回望期权蒙特卡洛定价
"""
import numpy as np

def mc_lookback_call(S0, T, r, sigma, N_paths=100000, N_steps=252):
    """浮动执行价回望看涨期权"""
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

    S_min = np.min(S, axis=1)
    payoffs = S[:, -1] - S_min
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)
    return price, se

S0, T, r, sigma = 100, 1.0, 0.05, 0.2
lb_price, lb_se = mc_lookback_call(S0, T, r, sigma)
print(f"回望看涨期权: {lb_price:.6f} +/- {lb_se:.6f}")
```

### 4.4.5 练习题

**练习4.4.1** 实现离散和连续观测的亚式期权MC定价，比较两者差异。

**练习4.4.2** 实现双障碍期权（Double Barrier Option）的MC定价。

**练习4.4.3** 使用控制变量法（以几何平均亚式作为控制变量）提高算术平均亚式期权的MC精度。

**练习4.4.4** 实现巴黎期权（Parisian Option）的MC定价——标的资产价格需要在障碍水平上方持续一定时间才触发敲出。

**练习4.4.5** 比较MC和FDM在定价亚式期权时的精度和效率。

### 4.4.6 练习题参考答案

**答案4.4.1**

```python
"""离散 vs 连续观测亚式期权"""
import numpy as np
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
# 离散：使用路径上的离散点
# 连续：使用更多观测点近似
for n_obs in [12, 52, 252, 1000, 10000]:
    p, se = mc_asian_call(S0, K, T, r, sigma, 50000, n_obs)
    print(f"离散{n_obs:>5d}次: {p:.6f}")
# 连续极限：使用解析近似
```

**答案4.4.2**

```python
"""双障碍期权MC定价"""
import numpy as np
def mc_double_barrier(S0, K, T, r, sigma, H_up, H_down, N_paths=100000, N_steps=252):
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
    S_max = np.max(S, axis=1); S_min = np.min(S, axis=1)
    active = (S_max < H_up) & (S_min > H_down)
    payoffs = np.maximum(S[:, -1] - K, 0) * active
    return np.exp(-r*T) * np.mean(payoffs)
```

**答案4.4.3**

```python
"""控制变量法提高亚式期权精度"""
import numpy as np
from scipy.stats import norm
def mc_asian_cv(S0, K, T, r, sigma, N_paths=100000, N_steps=252):
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
    arith_avg = np.mean(S[:, 1:], axis=1)
    geom_avg = np.exp(np.mean(np.log(S[:, 1:]), axis=1))
    arith_payoff = np.maximum(arith_avg - K, 0)
    geom_payoff = np.maximum(geom_avg - K, 0)
    # 几何平均有解析解
    sigma_a = sigma * np.sqrt((N_steps+1)*(2*N_steps+1)/(6*N_steps**2))
    mu_a = (r-0.5*sigma**2)*(N_steps+1)/(2*N_steps) + 0.5*sigma_a**2
    d1 = (np.log(S0/K) + (mu_a+0.5*sigma_a**2)*T) / (sigma_a*np.sqrt(T))
    d2 = d1 - sigma_a*np.sqrt(T)
    geom_exact = S0*np.exp(mu_a*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    # 控制变量调整
    c = -np.cov(arith_payoff, geom_payoff)[0,1] / np.var(geom_payoff)
    adjusted = np.exp(-r*T) * (np.mean(arith_payoff) + c*(np.mean(geom_payoff) - geom_exact*np.exp(r*T)))
    return adjusted
```

**答案4.4.4**

```python
"""巴黎期权MC定价"""
import numpy as np
def mc_parisian(S0, K, T, r, sigma, H, D, N_paths=100000, N_steps=252):
    """巴黎期权：S需要在H上方连续D天以上才敲出"""
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
    # 检查连续超过H的天数
    above = S[:, 1:] >= H
    knocked = np.zeros(N_paths, dtype=bool)
    for i in range(len(above[0]) - D + 1):
        consecutive = np.all(above[:, i:i+D], axis=1)
        knocked |= consecutive
    payoffs = np.maximum(S[:, -1] - K, 0) * (~knocked)
    return np.exp(-r*T) * np.mean(payoffs)
```

**答案4.4.5**

MC在定价亚式期权时优势明显：
1. FDM需要增加"平均价格"作为额外维度，计算量指数增长
2. MC只需增加路径上的观测点，计算量线性增长
3. MC精度不受路径依赖复杂度影响
4. 但MC收敛速度慢（$O(1/\sqrt{N})$），FDM在低维问题中精度更高

---

## 4.5 美式期权蒙特卡洛

### 4.5.1 美式期权的挑战（最优停止问题）

美式期权可以在到期前的任何时间行权，其定价是一个**最优停止问题（Optimal Stopping Problem）**：

$$V(S, t) = \sup_{\tau \in [t, T]} \mathbb{E}^Q\left[e^{-r(\tau-t)} \text{Payoff}(S_\tau)\right]$$

其中 $\tau$ 是停时（行权时间），sup表示在所有可能的行权策略中选择最优的。

**挑战：** 标准MC只能估计固定时间点的期望值，无法直接处理"最优停止"问题。

### 4.5.2 最小二乘蒙特卡洛（Longstaff-Schwartz方法）

**Longstaff-Schwartz (2001) 方法**是解决美式期权MC定价的最重要方法。

**核心思想：** 在每个可能行权的时间步，使用**最小二乘回归**估计继续持有的条件期望价值，与立即行权的价值比较，决定是否行权。

**算法步骤：**

1. 生成 $N$ 条路径，每条路径有 $M$ 个时间步
2. 从到期日 $T$ 开始反向归纳
3. 在每个时间步 $t_k$：
   a. 对每个路径，计算立即行权的价值：$h_k = \text{Payoff}(S_{t_k})$
   b. 对"在路径上"（$S_{t_k}$ 在行权区域附近）的路径，收集继续持有的价值
   c. 使用基函数 $\{\phi_j(S_{t_k})\}$ 对继续持有价值做最小二乘回归
   d. 估计继续持有价值：$\hat{V}_k = \sum_j \beta_j \phi_j(S_{t_k})$
   e. 如果 $h_k > \hat{V}_k$，则行权；否则继续持有
4. 期权价格 = 所有路径贴现后的行权收益的均值

**基函数选择：**

常用的基函数包括：
- 多项式基：$1, S, S^2, S^3$
- Laguerre多项式
- Hermite多项式
- 分段线性函数

### 4.5.3 回归基函数选择

基函数的选择对LSMC方法的精度和稳定性有重要影响。

**经验法则：**
1. 使用3-5个基函数通常足够
2. 多项式阶数不宜过高（避免过拟合）
3. 常用选择：$\{1, x, x^2, x^3\}$ 或 $\{1, x, x^2, \max(x-K, 0)\}$

### 4.5.4 Python完整实现LSMC

```python
"""
最小二乘蒙特卡洛（LSMC）定价美式看跌期权
Longstaff-Schwartz (2001) 方法
"""
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def lsmc_american_put(S0, K, T, r, sigma, N_paths=50000, N_steps=50,
                       poly_degree=3, seed=42):
    """
    LSMC方法定价美式看跌期权
    """
    np.random.seed(seed)
    dt = T / N_steps

    # 生成路径
    S = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

    # 到期收益
    payoff = np.maximum(K - S, 0)
    V = payoff.copy()  # 价值矩阵

    # 贴现因子
    df = np.exp(-r * dt)

    # 反向归纳
    for t in range(N_steps - 1, 0, -1):
        # 立即行权的价值
        exercise = payoff[:, t]

        # 找到价内路径（有行权价值的路径）
        in_money = exercise > 0
        if np.sum(in_money) < poly_degree + 1:
            continue

        # 继续持有的价值（贴现后的下一步价值）
        continuation = V[:, t+1] * df

        # 构造回归矩阵（多项式基函数）
        X = np.zeros((np.sum(in_money), poly_degree + 1))
        S_itm = S[in_money, t]
        for d in range(poly_degree + 1):
            X[:, d] = S_itm ** d

        # 最小二乘回归
        Y = continuation[in_money]
        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        except:
            continue

        # 估计继续持有价值
        cont_value = X @ beta

        # 行权决策
        exercise_decision = exercise[in_money] > cont_value

        # 更新价值
        V[in_money, t] = np.where(exercise_decision, exercise[in_money], continuation[in_money])

        # 对于已行权的路径，后续时间步价值设为0
        # （实际上这些路径已经"死"了）
        exercised_idx = np.where(in_money)[0][exercise_decision]
        V[exercised_idx, :t] = 0

    # 期权价格 = t=0时刻的贴现价值均值
    # 注意：需要从每条路径的实际行权时间点贴现
    # 简化版：使用V[:, 1] * df作为t=0的价值
    price = np.mean(V[:, 1]) * df

    return price, S, V

# ==================== 运行 ====================
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

lsmc_price, S_paths, V_matrix = lsmc_american_put(S0, K, T, r, sigma)

# 二叉树参考解
def binomial_american_put(S0, K, T, r, sigma, N=5000):
    dt = T / N
    u = np.exp(sigma*np.sqrt(dt)); d = 1/u
    p = (np.exp(r*dt) - d) / (u - d)
    V = np.maximum(K - S0 * d**np.arange(N+1) * u**np.arange(N+1)[::-1], 0)
    for i in range(N-1, -1, -1):
        S_vec = S0 * d**np.arange(i+1) * u**np.arange(i+1)[::-1]
        V = np.exp(-r*dt) * (p*V[1:] + (1-p)*V[:-1])
        V = np.maximum(V, K - S_vec)
    return V[0]

bt_price = binomial_american_put(S0, K, T, r, sigma)
eu_price = K*np.exp(-r*T)*norm.cdf(-0.426657) - S0*norm.cdf(-0.626657)

print("=" * 60)
print("美式看跌期权LSMC定价结果")
print("=" * 60)
print(f"LSMC价格:       {lsmc_price:.6f}")
print(f"二叉树参考:     {bt_price:.6f}")
print(f"欧式解析解:     {eu_price:.6f}")
print(f"提前行权溢价:   {lsmc_price - eu_price:.6f}")

# ==================== 不同基函数阶数的影响 ====================
print("\n基函数阶数对LSMC价格的影响:")
for deg in [1, 2, 3, 4, 5]:
    p, _, _ = lsmc_american_put(S0, K, T, r, sigma, poly_degree=deg)
    print(f"  阶数={deg}: 价格={p:.6f}, 与二叉树差异={abs(p-bt_price):.6f}")

# ==================== 可视化 ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. 部分路径
for i in range(min(20, len(S_paths))):
    axes[0].plot(np.linspace(0, T, 51), S_paths[i], alpha=0.5, lw=1)
axes[0].axhline(y=K, color='r', linestyle='--', lw=2, label=f'K={K}')
axes[0].set_xlabel('时间'); axes[0].set_ylabel('价格')
axes[0].set_title('LSMC路径模拟'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

# 2. 行权边界
exercise_boundary = []
for t_step in range(51):
    in_money = K - S_paths[:, t_step] > 0
    if np.sum(in_money) > 0:
        # 在价内路径中，找到行权/不行权的分界点
        S_itm = S_paths[in_money, t_step]
        V_itm = V_matrix[in_money, t_step]
        payoff_itm = np.maximum(K - S_itm, 0)
        # 行权边界大约在 payoff = continuation_value 的位置
        exercise_boundary.append(np.percentile(S_itm[payoff_itm >= V_itm], 50) if np.any(payoff_itm >= V_itm) else K)
    else:
        exercise_boundary.append(K)

axes[1].plot(np.linspace(0, T, 51), exercise_boundary, 'b-', lw=2)
axes[1].set_xlabel('时间'); axes[1].set_ylabel('$S_f(t)$')
axes[1].set_title('最优行权边界（LSMC估计）')
axes[1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig('lsmc_american_put.png', dpi=150, bbox_inches='tight')
plt.show()
```

### 4.5.5 练习题

**练习4.5.1** 使用LSMC方法定价美式看涨期权（标的资产不支付股息时应等于欧式期权）。

**练习4.5.2** 使用Laguerre多项式作为基函数，与多项式基函数对比。

**练习4.5.3** 研究路径数量和时间步数对LSMC价格的影响。

**练习4.5.4** 实现美式期权的**Broadie-Glasserman方法**（随机网格方法），与LSMC对比。

**练习4.5.5** 使用LSMC方法计算美式期权的Delta。

### 4.5.6 练习题参考答案

**答案4.5.1**

```python
"""LSMC美式看涨（无股息）"""
import numpy as np
def lsmc_american_call(S0, K, T, r, sigma, N_paths=50000, N_steps=50):
    np.random.seed(42)
    dt = T / N_steps
    S = np.zeros((N_paths, N_steps+1)); S[:, 0] = S0
    for i in range(N_steps):
        Z = np.random.standard_normal(N_paths)
        S[:, i+1] = S[:, i] * np.exp((r-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
    payoff = np.maximum(S - K, 0); V = payoff.copy()
    df = np.exp(-r*dt)
    for t in range(N_steps-1, 0, -1):
        exercise = payoff[:, t]
        in_money = exercise > 0
        if np.sum(in_money) < 4: continue
        continuation = V[:, t+1] * df
        X = np.column_stack([np.ones(np.sum(in_money)), S[in_money, t], S[in_money, t]**2])
        beta = np.linalg.lstsq(X, continuation[in_money], rcond=None)[0]
        cont_value = X @ beta
        decision = exercise[in_money] > cont_value
        V[in_money, t] = np.where(decision, exercise[in_money], continuation[in_money])
    return np.mean(V[:, 1]) * df

from scipy.stats import norm
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
am_call = lsmc_american_call(S0, K, T, r, sigma)
eu_call = S0*norm.cdf(0.626657) - K*np.exp(-r*T)*norm.cdf(0.426657)
print(f"美式看涨: {am_call:.6f}, 欧式看涨: {eu_call:.6f}")
# 无股息时应近似相等
```

**答案4.5.2**

Laguerre多项式 $L_n(x)$ 是在 $[0, \infty)$ 上关于权重 $e^{-x}$ 正交的多项式。在LSMC中使用时，将 $S/K$ 映射到 $[0, \infty)$ 后使用Laguerre多项式作为基函数。通常使用前3-5个Laguerre多项式即可获得良好效果。

**答案4.5.3**

```python
"""路径数和时间步数的影响"""
import numpy as np
print("路径数影响:")
for N in [1000, 5000, 10000, 50000, 100000]:
    p, _, _ = lsmc_american_put(100, 100, 1.0, 0.05, 0.2, N_paths=N)
    print(f"  N={N:>6d}: {p:.6f}")
print("\n时间步数影响:")
for ns in [10, 20, 50, 100, 200]:
    p, _, _ = lsmc_american_put(100, 100, 1.0, 0.05, 0.2, N_steps=ns)
    print(f"  steps={ns:>3d}: {p:.6f}")
```

**答案4.5.4**

Broadie-Glasserman方法使用随机网格（随机化的行权时间点），在每个随机时间点上估计行权价值。相比LSMC，BG方法的理论基础更严格，但实现更复杂，计算量更大。

**答案4.5.5**

```python
"""LSMC计算美式期权Delta"""
import numpy as np
dS = 0.01
p_up, _, _ = lsmc_american_put(S0+dS, K, T, r, sigma)
p_down, _, _ = lsmc_american_put(S0-dS, K, T, r, sigma)
delta = (p_up - p_down) / (2*dS)
print(f"LSMC Delta: {delta:.6f}")
```

---

## 4.6 方差缩减技术

### 4.6.1 对偶变量法（Antithetic Variates）

**原理：**

如果 $Z \sim \mathcal{N}(0,1)$，则 $-Z \sim \mathcal{N}(0,1)$ 且 $\text{Cov}(f(Z), f(-Z)) \leq 0$。

利用这一性质，构造对偶估计量：

$$\hat{C}_{\text{AV}} = \frac{1}{N}\sum_{i=1}^{N} \frac{C_i(Z_i) + C_i(-Z_i)}{2}$$

**方差缩减：**

$$\text{Var}(\hat{C}_{\text{AV}}) = \frac{1}{4N}\sum_{i=1}^{N} \text{Var}(C_i(Z_i) + C_i(-Z_i))$$

$$= \frac{1}{2N}\left(\text{Var}(C(Z)) + \text{Cov}(C(Z), C(-Z))\right)$$

由于 $\text{Cov}(C(Z), C(-Z)) \leq 0$，方差被缩减。

**Python实现与效果验证：**

```python
"""
对偶变量法方差缩减
"""
import numpy as np
from scipy.stats import norm

def mc_call_antithetic(S0, K, T, r, sigma, N_paths=100000):
    """对偶变量法MC定价欧式看涨期权"""
    Z = np.random.standard_normal(N_paths // 2)
    S_T_plus = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    S_T_minus = S0 * np.exp((r - 0.5*sigma**2)*T - sigma*np.sqrt(T)*Z)

    payoff_plus = np.maximum(S_T_plus - K, 0)
    payoff_minus = np.maximum(S_T_minus - K, 0)

    # 对偶估计
    payoffs = (payoff_plus + payoff_minus) / 2
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths // 2)

    # 对比标准MC
    Z_all = np.random.standard_normal(N_paths)
    S_T_all = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z_all)
    payoff_all = np.maximum(S_T_all - K, 0)
    std_price = np.exp(-r*T) * np.mean(payoff_all)
    std_se = np.exp(-r*T) * np.std(payoff_all) / np.sqrt(N_paths)

    return price, se, std_price, std_se

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
av_price, av_se, std_price, std_se = mc_call_antithetic(S0, K, T, r, sigma, 1000000)

print("=" * 60)
print("对偶变量法效果验证")
print("=" * 60)
print(f"标准MC:   价格={std_price:.6f}, SE={std_se:.6f}")
print(f"对偶MC:   价格={av_price:.6f}, SE={av_se:.6f}")
print(f"方差缩减比: {(std_se/av_se)**2:.2f}x")

# 方差缩减比随N的变化
print("\n不同N下的方差缩减比:")
for N in [1000, 5000, 10000, 50000, 100000]:
    av_p, av_se, std_p, std_se = mc_call_antithetic(S0, K, T, r, sigma, N)
    ratio = (std_se / av_se)**2
    print(f"  N={N:>6d}: 标准SE={std_se:.6f}, 对偶SE={av_se:.6f}, 缩减比={ratio:.2f}x")
```

### 4.6.2 控制变量法（Control Variates）

**原理：**

设 $Y$ 是我们想估计的量（期权收益），$X$ 是一个与 $Y$ 相关且期望已知的量（控制变量）。

控制变量估计量：

$$\hat{C}_{\text{CV}} = \bar{Y} - c(\bar{X} - \mathbb{E}[X])$$

其中 $c$ 是控制变量系数。

**最优控制变量权重：**

$$c^* = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$

此时方差为：

$$\text{Var}(\hat{C}_{\text{CV}}) = \text{Var}(\bar{Y})(1 - \rho_{YX}^2)$$

其中 $\rho_{YX}$ 是 $Y$ 和 $X$ 的相关系数。相关系数越大，方差缩减效果越好。

**常用控制变量：**
- 欧式期权的控制变量：标的资产终端价格 $S_T$
- 亚式期权的控制变量：几何平均亚式（有解析解）
- 路径依赖期权的控制变量：对应的欧式期权

**Python实现：**

```python
"""
控制变量法方差缩减
"""
import numpy as np
from scipy.stats import norm

def mc_call_control_variate(S0, K, T, r, sigma, N_paths=100000):
    """控制变量法MC定价欧式看涨期权（以S_T为控制变量）"""
    Z = np.random.standard_normal(N_paths)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)

    # 待估计量：期权收益
    Y = np.maximum(S_T - K, 0)

    # 控制变量：S_T
    X = S_T
    E_X = S0 * np.exp(r * T)  # E[S_T] 在风险中性测度下

    # 最优控制变量权重
    c_star = np.cov(Y, X)[0, 1] / np.var(X)

    # 控制变量调整
    Y_adjusted = Y - c_star * (X - E_X)

    price = np.exp(-r*T) * np.mean(Y_adjusted)
    se = np.exp(-r*T) * np.std(Y_adjusted) / np.sqrt(N_paths)

    # 标准MC
    std_price = np.exp(-r*T) * np.mean(Y)
    std_se = np.exp(-r*T) * np.std(Y) / np.sqrt(N_paths)

    return price, se, std_price, std_se, c_star

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
cv_price, cv_se, std_price, std_se, c_star = mc_call_control_variate(S0, K, T, r, sigma)

print("=" * 60)
print("控制变量法效果验证")
print("=" * 60)
print(f"标准MC:   价格={std_price:.6f}, SE={std_se:.6f}")
print(f"控制变量: 价格={cv_price:.6f}, SE={cv_se:.6f}")
print(f"最优权重: c*={c_star:.6f}")
print(f"方差缩减比: {(std_se/cv_se)**2:.2f}x")
```

### 4.6.3 重要性抽样（Importance Sampling）

**原理：**

改变概率测度，使得"重要"区域（对期望贡献大的区域）被更频繁地采样，然后通过似然比（Likelihood Ratio）校正。

$$\mathbb{E}^P[f(X)] = \mathbb{E}^Q\left[f(X) \frac{dP}{dQ}(X)\right]$$

其中 $\frac{dP}{dQ}$ 是Radon-Nikodym导数（似然比）。

**在期权定价中的应用：**

对于深度虚值期权，大部分路径的收益为零，MC效率很低。通过将漂移率向有利方向调整，增加ITM路径的比例。

```python
"""
重要性抽样MC定价（深度虚值期权）
"""
import numpy as np
from scipy.stats import norm

def mc_call_importance_sampling(S0, K, T, r, sigma, mu_shift, N_paths=100000):
    """
    重要性抽样MC定价欧式看涨期权
    mu_shift: 漂移率调整量
    """
    Z = np.random.standard_normal(N_paths)
    # 使用调整后的漂移率生成路径
    S_T = S0 * np.exp((r + mu_shift - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)

    # 似然比
    lr = np.exp(-mu_shift*Z*np.sqrt(T) - 0.5*mu_shift**2*T)

    payoffs = np.maximum(S_T - K, 0) * lr
    price = np.exp(-r*T) * np.mean(payoffs)
    se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N_paths)
    return price, se

S0, K, T, r, sigma = 100, 120, 1.0, 0.05, 0.2  # 深度虚值
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

print(f"深度虚值期权 BS={bs_price:.6f}")
for mu in [0, 0.1, 0.2, 0.3, 0.5]:
    p, se = mc_call_importance_sampling(S0, K, T, r, sigma, mu)
    print(f"  mu_shift={mu:.1f}: 价格={p:.6f}, SE={se:.6f}")
```

### 4.6.4 分层抽样（Stratified Sampling）

**原理：**

将样本空间划分为若干层（strata），在每层中独立采样，然后加权平均。

$$\hat{\mu} = \sum_{h=1}^{H} w_h \bar{X}_h$$

其中 $w_h$ 是第 $h$ 层的权重，$\bar{X}_h$ 是第 $h$ 层的样本均值。

**方差：**

$$\text{Var}(\hat{\mu}) = \sum_{h=1}^{H} w_h^2 \frac{\sigma_h^2}{N_h}$$

当层内方差小于总体方差时，分层抽样比简单MC更精确。

```python
"""
分层抽样MC定价
"""
import numpy as np
from scipy.stats import norm

def mc_call_stratified(S0, K, T, r, sigma, N_strata=100, N_per_stratum=1000):
    """分层抽样MC定价欧式看涨期权"""
    total_N = N_strata * N_per_stratum
    prices = []

    for h in range(N_strata):
        # 在第h层均匀采样
        u_low = h / N_strata
        u_high = (h + 1) / N_strata
        U = np.random.uniform(u_low, u_high, N_per_stratum)
        Z = norm.ppf(U)  # 转换为正态分布

        S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
        payoffs = np.maximum(S_T - K, 0)
        prices.append(np.mean(payoffs))

    price = np.exp(-r*T) * np.mean(prices)
    se = np.exp(-r*T) * np.std(prices) / np.sqrt(N_strata)
    return price, se

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
strat_price, strat_se = mc_call_stratified(S0, K, T, r, sigma)
std_se_ref = 0.4  # 参考标准误差

print(f"分层抽样: 价格={strat_price:.6f}, SE={strat_se:.6f}")
```

### 4.6.5 各方法效果对比实验

```python
"""
方差缩减技术全面对比
"""
import numpy as np
from scipy.stats import norm

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
bs_price = S0*norm.cdf(0.626657) - K*np.exp(-r*T)*norm.cdf(0.426657)

print("=" * 80)
print("方差缩减技术全面对比")
print(f"BS解析解: {bs_price:.6f}")
print("=" * 80)
print(f"{'方法':<20} {'价格':<12} {'SE':<12} {'方差缩减比':<12}")
print("-" * 60)

N = 100000

# 标准MC
Z = np.random.standard_normal(N)
S_T = S0 * np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
payoffs = np.maximum(S_T - K, 0)
std_se = np.exp(-r*T) * np.std(payoffs) / np.sqrt(N)
std_price = np.exp(-r*T) * np.mean(payoffs)
print(f"{'标准MC':<20} {std_price:<12.6f} {std_se:<12.6f} {'1.00x':<12}")

# 对偶变量法
Z_half = np.random.standard_normal(N//2)
S_T_p = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z_half)
S_T_m = S0*np.exp((r-0.5*sigma**2)*T - sigma*np.sqrt(T)*Z_half)
av_payoffs = (np.maximum(S_T_p-K,0) + np.maximum(S_T_m-K,0)) / 2
av_se = np.exp(-r*T)*np.std(av_payoffs)/np.sqrt(N//2)
av_price = np.exp(-r*T)*np.mean(av_payoffs)
print(f"{'对偶变量':<20} {av_price:<12.6f} {av_se:<12.6f} {(std_se/av_se)**2:<12.2f}x")

# 控制变量法
X = S_T; E_X = S0*np.exp(r*T)
c = np.cov(payoffs, X)[0,1] / np.var(X)
cv_payoffs = payoffs - c*(X - E_X)
cv_se = np.exp(-r*T)*np.std(cv_payoffs)/np.sqrt(N)
cv_price = np.exp(-r*T)*np.mean(cv_payoffs)
print(f"{'控制变量':<20} {cv_price:<12.6f} {cv_se:<12.6f} {(std_se/cv_se)**2:<12.2f}x")

# 对偶 + 控制变量
av_X_p = S_T_p; av_X_m = S_T_m
av_X = (av_X_p + av_X_m) / 2
av_Y = av_payoffs
c2 = np.cov(av_Y, av_X)[0,1] / np.var(av_X)
acv_payoffs = av_Y - c2*(av_X - E_X)
acv_se = np.exp(-r*T)*np.std(acv_payoffs)/np.sqrt(N//2)
acv_price = np.exp(-r*T)*np.mean(acv_payoffs)
print(f"{'对偶+控制变量':<20} {acv_price:<12.6f} {acv_se:<12.6f} {(std_se/acv_se)**2:<12.2f}x")
```

### 4.6.6 练习题

**练习4.6.1** 证明对偶变量法的方差缩减效果取决于 $f(Z)$ 的单调性。

**练习4.6.2** 使用欧式看跌期权价格作为控制变量，提高欧式看涨期权的MC精度。

**练习4.6.3** 实现重要性抽样定价深度虚值看跌期权。

**练习4.6.4** 比较分层抽样和准随机序列在定价欧式期权时的效果。

**练习4.6.5** 组合使用多种方差缩减技术，实现最大方差缩减。

### 4.6.7 练习题参考答案

**答案4.6.1**

如果 $f$ 是单调递增函数，则 $f(Z)$ 和 $f(-Z)$ 负相关（因为 $Z$ 和 $-Z$ 负相关），对偶变量法有效。如果 $f$ 不是单调的（如数字期权的收益函数），对偶变量法可能无效甚至增加方差。

**答案4.6.2**

```python
"""以看跌期权为控制变量定价看涨期权"""
import numpy as np
from scipy.stats import norm
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
N = 100000
Z = np.random.standard_normal(N)
S_T = S0 * np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
Y_call = np.maximum(S_T - K, 0)
Y_put = np.maximum(K - S_T, 0)
E_put = K*np.exp(-r*T)*norm.cdf(-(np.log(S0/K)+(r-0.5*sigma**2)*T)/(sigma*np.sqrt(T))) \
        - S0*norm.cdf(-(np.log(S0/K)+(r+0.5*sigma**2)*T)/(sigma*np.sqrt(T)))
c = np.cov(Y_call, Y_put)[0,1] / np.var(Y_put)
adjusted = Y_call - c*(Y_put - E_put*np.exp(r*T))
price = np.exp(-r*T)*np.mean(adjusted)
se = np.exp(-r*T)*np.std(adjusted)/np.sqrt(N)
print(f"控制变量(put): 价格={price:.6f}, SE={se:.6f}")
```

**答案4.6.3**

```python
"""重要性抽样定价深度虚值看跌期权"""
import numpy as np
from scipy.stats import norm
S0, K, T, r, sigma = 100, 80, 1.0, 0.05, 0.2  # 深度虚值看跌
mu_shift = -0.3  # 向下调整漂移
N = 100000
Z = np.random.standard_normal(N)
S_T = S0*np.exp((r+mu_shift-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
lr = np.exp(-mu_shift*Z*np.sqrt(T) - 0.5*mu_shift**2*T)
payoffs = np.maximum(K - S_T, 0) * lr
price = np.exp(-r*T)*np.mean(payoffs)
se = np.exp(-r*T)*np.std(payoffs)/np.sqrt(N)
print(f"IS看跌: {price:.6f} +/- {se:.6f}")
```

**答案4.6.4**

分层抽样和准随机序列（Sobol）都能提高MC精度。分层抽样通过确保样本在空间中均匀分布来减少方差；Sobol序列通过确定性低差异序列来加速收敛。对于低维问题（1-5维），Sobol通常更有效；对于高维问题，分层抽样的优势更稳定。

**答案4.6.5**

```python
"""组合方差缩减：对偶 + 控制变量 + Sobol"""
import numpy as np
from scipy.stats import norm, qmc
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
N = 50000
sampler = qmc.Sobol(d=1, scramble=True)
U = sampler.random(N//2)
Z1 = norm.ppf(U); Z2 = -Z1  # 对偶
S_T1 = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z1)
S_T2 = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z2)
Y1 = np.maximum(S_T1-K,0); Y2 = np.maximum(S_T2-K,0)
Y = (Y1+Y2)/2; X = (S_T1+S_T2)/2
E_X = S0*np.exp(r*T)
c = np.cov(Y, X)[0,1]/np.var(X)
adjusted = Y - c*(X - E_X)
price = np.exp(-r*T)*np.mean(adjusted)
se = np.exp(-r*T)*np.std(adjusted)/np.sqrt(N//2)
print(f"组合方法: {price:.6f} +/- {se:.6f}")
```

---

## 4.7 希腊值蒙特卡洛估计

### 4.7.1 有限差分法估计Greeks

**Delta估计：**

$$\Delta = \frac{\partial V}{\partial S} \approx \frac{V(S_0 + \Delta S) - V(S_0 - \Delta S)}{2\Delta S}$$

**关键：** 使用**相同的随机数**计算 $V(S_0 + \Delta S)$ 和 $V(S_0 - \Delta S)$，以减少方差。

**Gamma估计：**

$$\Gamma = \frac{\partial^2 V}{\partial S^2} \approx \frac{V(S_0 + \Delta S) - 2V(S_0) + V(S_0 - \Delta S)}{(\Delta S)^2}$$

**Vega估计：**

$$\mathcal{V} = \frac{\partial V}{\partial \sigma} \approx \frac{V(\sigma + \Delta\sigma) - V(\sigma - \Delta\sigma)}{2\Delta\sigma}$$

```python
"""
有限差分法估计Greeks（使用相同随机数）
"""
import numpy as np
from scipy.stats import norm

def mc_greeks_fd(S0, K, T, r, sigma, N_paths=100000):
    """有限差分法估计Greeks"""
    dS = 0.01 * S0  # 价格扰动
    dsigma = 0.001   # 波动率扰动

    # 使用相同的随机数
    Z = np.random.standard_normal(N_paths)

    # Delta: V(S+dS) - V(S-dS)
    S_T_up = (S0+dS) * np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    S_T_down = (S0-dS) * np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    V_up = np.exp(-r*T) * np.mean(np.maximum(S_T_up - K, 0))
    V_down = np.exp(-r*T) * np.mean(np.maximum(S_T_down - K, 0))
    delta = (V_up - V_down) / (2*dS)

    # Gamma: V(S+dS) - 2V(S) + V(S-dS)
    S_T = S0 * np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    V_mid = np.exp(-r*T) * np.mean(np.maximum(S_T - K, 0))
    gamma = (V_up - 2*V_mid + V_down) / dS**2

    # Vega: V(sigma+dsigma) - V(sigma-dsigma)
    S_T_vup = S0 * np.exp((r-0.5*(sigma+dsigma)**2)*T + (sigma+dsigma)*np.sqrt(T)*Z)
    S_T_vdn = S0 * np.exp((r-0.5*(sigma-dsigma)**2)*T + (sigma-dsigma)*np.sqrt(T)*Z)
    V_vup = np.exp(-r*T) * np.mean(np.maximum(S_T_vup - K, 0))
    V_vdn = np.exp(-r*T) * np.mean(np.maximum(S_T_vdn - K, 0))
    vega = (V_vup - V_vdn) / (2*dsigma)

    # Theta: V(T-dt) - V(T)
    dt_small = 0.001
    S_T_theta = S0 * np.exp((r-0.5*sigma**2)*(T-dt_small) + sigma*np.sqrt(T-dt_small)*Z)
    V_theta = np.exp(-r*(T-dt_small)) * np.mean(np.maximum(S_T_theta - K, 0))
    theta = -(V_theta - V_mid) / dt_small

    return delta, gamma, vega, theta

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
delta, gamma, vega, theta = mc_greeks_fd(S0, K, T, r, sigma)

# BS解析Greeks
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_delta = norm.cdf(d1)
bs_gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
bs_vega = S0 * np.sqrt(T) * norm.pdf(d1)
bs_theta = -S0*norm.pdf(d1)*sigma/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)

print("=" * 60)
print("Greeks蒙特卡洛估计（有限差分法）")
print("=" * 60)
print(f"{'Greek':<10} {'MC估计':<15} {'BS解析':<15} {'误差':<12}")
print("-" * 55)
print(f"{'Delta':<10} {delta:<15.6f} {bs_delta:<15.6f} {abs(delta-bs_delta):.6f}")
print(f"{'Gamma':<10} {gamma:<15.6f} {bs_gamma:<15.6f} {abs(gamma-bs_gamma):.6f}")
print(f"{'Vega':<10} {vega:<15.6f} {bs_vega:<15.6f} {abs(vega-bs_vega):.6f}")
print(f"{'Theta':<10} {theta:<15.6f} {bs_theta:<15.6f} {abs(theta-bs_theta):.6f}")
```

### 4.7.2 路径导数法（Likelihood Ratio Method）

**原理：**

路径导数法（也称为似然比方法）利用概率密度函数对参数的导数来估计Greeks。

对于Delta：

$$\Delta = \frac{\partial}{\partial S_0} \mathbb{E}[e^{-rT} \max(S_T - K, 0)] = e^{-rT} \mathbb{E}\left[\max(S_T - K, 0) \cdot \frac{\partial \ln p(S_T|S_0)}{\partial S_0}\right]$$

对于GBM，$\ln S_T | S_0 \sim \mathcal{N}\left(\ln S_0 + (r-\frac{1}{2}\sigma^2)T, \sigma^2 T\right)$：

$$\frac{\partial \ln p(S_T|S_0)}{\partial S_0} = \frac{\ln(S_T/S_0) - (r-\frac{1}{2}\sigma^2)T}{\sigma^2 T S_0} + \frac{1}{S_0}$$

简化为：

$$\frac{\partial \ln p}{\partial S_0} = \frac{Z}{\sigma\sqrt{T} \cdot S_0}$$

其中 $Z = \frac{\ln(S_T/S_0) - (r-\frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}$。

```python
"""
路径导数法（Likelihood Ratio Method）估计Delta
"""
import numpy as np
from scipy.stats import norm

def mc_delta_lr(S0, K, T, r, sigma, N_paths=100000):
    """路径导数法估计Delta"""
    Z = np.random.standard_normal(N_paths)
    S_T = S0 * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(S_T - K, 0)

    # 似然比导数
    dl_dp = Z / (sigma * np.sqrt(T) * S0)

    # Delta估计
    delta = np.exp(-r*T) * np.mean(payoffs * dl_dp)
    se = np.exp(-r*T) * np.std(payoffs * dl_dp) / np.sqrt(N_paths)

    return delta, se

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
lr_delta, lr_se = mc_delta_lr(S0, K, T, r, sigma)
bs_delta = norm.cdf((np.log(S0/K) + (r+0.5*sigma**2)*T) / (sigma*np.sqrt(T)))

print(f"LR Delta: {lr_delta:.6f} +/- {lr_se:.6f}")
print(f"BS Delta: {bs_delta:.6f}")
print(f"误差: {abs(lr_delta - bs_delta):.6f}")
```

### 4.7.3 Python实现

```python
"""
Greeks估计方法全面对比
"""
import numpy as np
from scipy.stats import norm

S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
N = 1000000

# BS解析值
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
bs_delta = norm.cdf(d1)
bs_gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))

# 有限差分法
dS = 0.01
Z = np.random.standard_normal(N)
S_T_up = (S0+dS)*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
S_T_dn = (S0-dS)*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
S_T = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
fd_delta = (np.mean(np.maximum(S_T_up-K,0)) - np.mean(np.maximum(S_T_dn-K,0))) * np.exp(-r*T) / (2*dS)
fd_gamma = (np.mean(np.maximum(S_T_up-K,0)) - 2*np.mean(np.maximum(S_T-K,0)) + np.mean(np.maximum(S_T_dn-K,0))) * np.exp(-r*T) / dS**2

# 路径导数法
lr_delta = np.exp(-r*T) * np.mean(np.maximum(S_T-K,0) * Z / (sigma*np.sqrt(T)*S0))

print("=" * 60)
print("Greeks估计方法对比")
print("=" * 60)
print(f"{'方法':<20} {'Delta':<15} {'误差':<12}")
print("-" * 50)
print(f"{'BS解析':<20} {bs_delta:<15.6f}")
print(f"{'有限差分':<20} {fd_delta:<15.6f} {abs(fd_delta-bs_delta):.6f}")
print(f"{'路径导数':<20} {lr_delta:<15.6f} {abs(lr_delta-bs_delta):.6f}")
print(f"\n{'方法':<20} {'Gamma':<15} {'误差':<12}")
print("-" * 50)
print(f"{'BS解析':<20} {bs_gamma:<15.6f}")
print(f"{'有限差分':<20} {fd_gamma:<15.6f} {abs(fd_gamma-bs_gamma):.6f}")
```

### 4.7.4 练习题

**练习4.7.1** 使用路径导数法估计Vega和Rho。

**练习4.7.2** 比较有限差分法和路径导数法在估计Delta时的方差。

**练习4.7.3** 使用MC方法估计数字期权的Delta，讨论数字期权Greeks的特殊性。

**练习4.7.4** 实现Gamma的路径导数法估计。

**练习4.7.5** 使用对偶变量法提高Greeks估计的精度。

### 4.7.5 练习题参考答案

**答案4.7.1**

```python
"""路径导数法估计Vega"""
import numpy as np
from scipy.stats import norm
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
N = 1000000
Z = np.random.standard_normal(N)
S_T = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
payoffs = np.maximum(S_T - K, 0)
# d(ln p)/d(sigma) = (-sigma*T + Z*sqrt(T)) * Z/sigma
# 简化: d(ln p)/d(sigma) = (Z**2 - 1)/sigma - Z*sqrt(T)
dl_dsigma = (Z**2 - 1)/sigma - Z*np.sqrt(T)
vega_lr = np.exp(-r*T) * np.mean(payoffs * dl_dsigma)
print(f"LR Vega: {vega_lr:.6f}")
```

**答案4.7.2**

有限差分法需要两次MC模拟（或一次模拟两个价格），方差约为 $2\sigma^2/(2\Delta S)^2$。路径导数法只需一次模拟，但似然比乘子可能增加方差。对于光滑的收益函数（如欧式期权），有限差分法通常更精确；对于不连续收益函数（如数字期权），路径导数法更稳定。

**答案4.7.3**

数字期权的收益函数不连续（阶跃函数），有限差分法在阶跃点附近误差很大。路径导数法更适合，因为它直接对密度函数求导，不依赖于收益函数的光滑性。

**答案4.7.4**

```python
"""路径导数法估计Gamma"""
import numpy as np
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
N = 1000000
Z = np.random.standard_normal(N)
S_T = S0*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
payoffs = np.maximum(S_T - K, 0)
# Gamma的似然比: d^2(ln p)/dS0^2 = (Z^2-1)/(sigma^2*T*S0^2) - Z/(sigma*sqrt(T)*S0^2)
dl2 = ((Z**2 - 1)/(sigma**2*T) - Z/(sigma*np.sqrt(T))) / S0**2
gamma_lr = np.exp(-r*T) * np.mean(payoffs * dl2)
print(f"LR Gamma: {gamma_lr:.6f}")
```

**答案4.7.5**

```python
"""对偶变量法提高Greeks精度"""
import numpy as np
S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
dS = 0.01; N = 500000
Z = np.random.standard_normal(N//2)
# 对偶路径
S_T_up_p = (S0+dS)*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
S_T_up_m = (S0+dS)*np.exp((r-0.5*sigma**2)*T - sigma*np.sqrt(T)*Z)
S_T_dn_p = (S0-dS)*np.exp((r-0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
S_T_dn_m = (S0-dS)*np.exp((r-0.5*sigma**2)*T - sigma*np.sqrt(T)*Z)
V_up = np.exp(-r*T) * np.mean((np.maximum(S_T_up_p-K,0) + np.maximum(S_T_up_m-K,0))/2)
V_dn = np.exp(-r*T) * np.mean((np.maximum(S_T_dn_p-K,0) + np.maximum(S_T_dn_m-K,0))/2)
delta_av = (V_up - V_dn) / (2*dS)
print(f"对偶Delta: {delta_av:.6f}")
```

---

## Module 4 总结

本模块系统学习了蒙特卡洛方法在金融中的应用：

1. **MC基础**：大数定律、中心极限定理、$O(1/\sqrt{N})$ 收敛速度
2. **随机数生成**：逆变换法、Box-Muller、接受-拒绝法、准随机序列
3. **路径模拟**：Euler-Maruyama、Milstein方法、GBM路径生成
4. **期权定价**：欧式、亚式、障碍、回望期权的MC定价
5. **美式期权**：LSMC方法（Longstaff-Schwartz）
6. **方差缩减**：对偶变量、控制变量、重要性抽样、分层抽样
7. **Greeks估计**：有限差分法、路径导数法

**关键要点：**
- MC方法的维度无关性使其在高维问题中不可替代
- 方差缩减技术可以显著提高MC效率
- LSMC方法是美式期权MC定价的标准方法
- 组合使用多种方差缩减技术效果最佳
- 相同随机数的使用对Greeks估计至关重要

---

*CQF自学教程 Module 3-4 完毕。下一模块将学习数值积分与傅里叶变换方法。*
