# PPO 算法原理

## 面试定位

PPO（Proximal Policy Optimization）是 RLHF 经典管线里的核心算法。大模型应用算法岗面试通常会问：

- PPO 为什么比普通 policy gradient 稳定？
- clipped objective 怎么理解？
- RLHF 中为什么需要 reward model、reference model、value model？
- PPO 和 DPO/GRPO 的差异是什么？
- LLM 场景下 PPO 的工程成本为什么高？

一句话概括：

> PPO 通过限制新旧策略的概率比，让策略更新不要离旧策略太远，从而在可多轮利用采样数据的同时保持训练稳定。

## PPO 在 RLHF 中的位置

经典 RLHF 流程：

```mermaid
flowchart TD
    A["Pretrained LM"] --> B["SFT on instruction data"]
    B --> C["Collect preference data"]
    C --> D["Train reward model"]
    B --> E["Initialize policy model"]
    B --> F["Reference model, frozen"]
    D --> G["PPO RL training"]
    E --> G
    F --> G
    G --> H["Aligned model"]
```

训练时常见模型组件：

| 组件 | 是否训练 | 作用 |
|---|---|---|
| policy / actor | 训练 | 生成回答并被 PPO 更新 |
| reference model | 冻结 | 约束 policy 不要偏离 SFT 模型太远 |
| reward model | 冻结 | 给完整回答打偏好分 |
| value / critic | 训练 | 估计状态价值，降低 policy gradient 方差 |

## Reward Model 和 Critic 从哪里来

面试里很容易把 `reward model` 和 `critic/value model` 混在一起。它们都输出标量，但来源、训练目标和训练阶段不同。

### Reward Model 怎么得到

reward model 通常在 PPO 之前单独训练：

```mermaid
flowchart TD
    A["SFT model"] --> B["Sample multiple answers"]
    B --> C["Human preference labeling"]
    C --> D["chosen / rejected pairs"]
    D --> E["Train reward model with ranking loss"]
    E --> F["Frozen RM used by PPO"]
```

具体做法：

1. 用 SFT model 对同一个 prompt 生成多个候选回答。
2. 人类标注或偏好系统比较回答，得到 `chosen > rejected` 偏好对。
3. 用一个语言模型 backbone 加 scalar reward head，输入 `(prompt, response)`，输出标量 $r_\phi(x,y)$。
4. 用 Bradley-Terry / pairwise ranking loss 训练：

$$
\mathcal{L}_{RM}
=-\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
$$

其中 $y_w$ 是 chosen answer，$y_l$ 是 rejected answer。

训练完成后，reward model 在 PPO 阶段通常冻结，只负责给 policy 采样出的完整回答打分。它不是 PPO 的 critic，也不直接参与 policy 反向传播。

### Critic / Value Model 怎么得到

critic/value model 通常在 PPO 阶段训练出来：

```mermaid
flowchart TD
    A["SFT / policy backbone"] --> B["Add value head"]
    C["Policy rollout"] --> D["RM score + KL penalty"]
    D --> E["Compute return / advantage"]
    B --> F["Predict V(s_t)"]
    E --> G["Value loss"]
    F --> G
    G --> H["Update critic"]
```

常见初始化方式：

- 复用 SFT model 或当前 policy 的 transformer backbone，再加一个 value head。
- 有些实现让 actor 和 critic 共享部分 backbone，有些实现单独维护 critic 模型。
- value head 初始并不会天然懂“人类偏好”，它是在 PPO rollout 上用 return 作为监督信号逐步学出来的。

critic 的训练目标是拟合状态价值：

$$
V_\psi(s_t)\approx R_t
$$

对应 value loss：

$$
L^{VF}(\psi)=\left(V_\psi(s_t)-R_t\right)^2
$$

这里的 $R_t$ 来自 reward model 分数、KL penalty、可能的规则奖励或 reward shaping 组成的累计回报。critic 学的是“当前前缀继续生成，按当前 policy 平均能拿多少回报”，不是“这个回答在人类看来有多好”。

### 一句话区分

| 模型 | 训练数据 | 训练阶段 | PPO 阶段是否更新 | 输出含义 |
|---|---|---|---|---|
| reward model | 人类偏好对 `chosen/rejected` | PPO 前 | 通常冻结 | 完整回答的偏好分 |
| critic / value model | PPO rollout 的 return | PPO 中 | 更新 | 当前状态的期望回报 |
| reference model | SFT 权重 | PPO 前已有 | 冻结 | KL 约束参照分布 |

面试表达：

> RM 是偏好打分器，来自人类偏好排序；critic 是方差降低器，来自 PPO 过程中对 return 的拟合。RM 告诉模型“这个完整回答好不好”，critic 告诉 PPO“当前 token 前缀的平均基线是多少”。

## RL 视角下的 LLM

把 LLM 生成看作序列决策：

| RL 概念 | LLM 对应 |
|---|---|
| state $s_t$ | prompt + 已生成 token 前缀 |
| action $a_t$ | 下一个 token |
| policy $\pi_\theta(a_t\mid s_t)$ | 语言模型输出概率 |
| trajectory | 一整段 response |
| reward | reward model 分数、规则奖励或人工反馈 |
| episode end | 生成 EOS 或达到最大长度 |

LLM 的奖励通常是 sequence-level：完整回答生成后才打分。但 PPO 的梯度是 token-level：每个 token 都要分配 advantage。

## Policy Gradient 基础

目标是最大化期望回报：

$$
J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]
$$

REINFORCE 梯度：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t) A_t\right]
$$

其中 $A_t$ 是 advantage，表示当前动作比平均水平好多少：

$$
A_t = Q(s_t,a_t)-V(s_t)
$$

如果直接做 policy gradient，更新步子过大时新策略会远离采样数据对应的旧策略，训练容易崩。

## PPO 的核心：概率比与裁剪

PPO 使用旧策略采样，再用新策略多轮更新。关键是重要性采样比：

$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

clipped surrogate objective：

$$
L^{\text{CLIP}}(\theta)=
\mathbb{E}_t\left[
\min\left(
r_t(\theta)A_t,
\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right]
$$

直觉：

- 如果 advantage 为正，说明这个动作好，希望提高它的概率，但最多提高到 `1 + ε` 附近。
- 如果 advantage 为负，说明这个动作差，希望降低它的概率，但最多降低到 `1 - ε` 附近。
- 裁剪后的目标会阻止过激更新。

```mermaid
flowchart LR
    A["Old policy samples responses"] --> B["Compute rewards"]
    B --> C["Estimate advantages"]
    C --> D["Compute ratio pi_new / pi_old"]
    D --> E["Clip ratio"]
    E --> F["Update policy"]
    F --> G["Refresh old policy after rollout"]
```

## Value Loss 和 Entropy Bonus

PPO 可以把策略目标、价值误差和可选的熵奖励合成一个最大化目标：

$$
J_{\text{PPO}}(\theta,\psi)=L^{\text{CLIP}}(\theta)+\mathbb{E}_t\left[-c_1 L_t^{\text{VF}}(\psi)+c_2 S_\theta(s_t)\right]
$$

上文的 $L^{\text{CLIP}}$ 已经对采样步取平均。记 actor 的参数为 $\theta$，critic 的参数为 $\psi$。系数 $c_1$ 控制价值误差的权重，而 $c_2$ 控制熵奖励的权重。若优化器执行最小化，则训练损失取总目标的负值：

$$
\mathcal{L}_{\text{PPO}}(\theta,\psi)=-J_{\text{PPO}}(\theta,\psi)
$$

每个采样步的 value loss 衡量 critic 的预测与目标回报 $R_t$ 的平方误差：

$$
L_t^{\text{VF}}(\psi)=\left(V_\psi(s_t)-R_t\right)^2
$$

在 LLM 中，动作就是下一个 token，熵奖励使用当前前缀上的整个词表分布：

$$
S_\theta(s_t)=-\sum_{a\in\mathcal{V}}\pi_\theta(a\mid s_t)\log\pi_\theta(a\mid s_t)
$$

熵越高，预测分布越不集中。设 $c_2=0$ 就是不使用熵奖励。

## GAE：优势估计

PPO 常用 GAE（Generalized Advantage Estimation）估计 advantage：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

$$
A_t^{\text{GAE}}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}
$$

参数含义：

- `γ`：未来奖励折扣。
- `λ`：bias-variance tradeoff。
- `λ` 越大，方差更高但偏差更低；越小，估计更平滑但偏差更高。

LLM RLHF 中，很多奖励来自完整回答末尾，因此 value model 对训练稳定性很关键，但也带来额外显存和训练复杂度。

## KL 约束

RLHF 中只最大化 reward model 很危险，模型可能学会 reward hacking，或者偏离原语言模型导致胡言乱语。因此常加入 reference model KL 惩罚：

$$
R_{\text{total}}(x,y)=r_{\text{RM}}(x,y)-\beta \text{KL}\left(\pi_\theta(y|x)\|\pi_{\text{ref}}(y|x)\right)
$$

直觉：

- reward model 负责“更符合偏好”。
- reference KL 负责“不要偏离原模型太远”。
- `β` 越大，模型越保守；越小，越容易追求高奖励但失控。

## LLM PPO 训练流程

```mermaid
flowchart TD
    A["Policy samples responses"] --> B["Reward model scores responses"]
    A --> C["Reference model computes KL penalty"]
    A --> D["Value model estimates V(s_t)"]
    B --> E["Build total reward"]
    C --> E
    E --> F["Compute returns and advantages"]
    D --> F
    F --> G["PPO clipped objective"]
    G --> H["Update policy"]
    G --> I["Update value model"]
```

## 为什么 PPO 工程成本高

PPO-based RLHF 至少涉及多个模型副本：

- policy 生成。
- policy 训练。
- old policy 概率。
- reference model 概率。
- reward model 打分。
- value model 估值。

工程挑战：

- 显存大：多个模型或多个头。
- 吞吐低：需要在线生成 rollout。
- 超参敏感：KL 系数、clip range、reward scale、学习率都影响稳定性。
- 分布漂移：policy 更新后生成分布变化，reward model 可能被钻空子。
- 长回答 credit assignment 难：sequence-level reward 要分配给 token-level 动作。

## PPO vs DPO vs GRPO

| 算法 | 是否在线采样 | 是否需要 reward model | 是否需要 value model | 典型用途 |
|---|---|---|---|---|
| PPO | 是 | 是 | 是 | 经典 RLHF |
| DPO | 否 | 否，使用偏好对 | 否 | 离线偏好优化 |
| GRPO | 是 | 可用规则奖励/RM | 否 | 推理模型 RL，数学/代码 |

## 常见失败模式

| 问题               | 表现            | 原因          | 处理                            |
| ---------------- | ------------- | ----------- | ----------------------------- |
| KL 爆炸            | 输出风格突变，质量崩    | 更新过大或 KL 太低 | 增大 β，降学习率                     |
| reward hacking   | 奖励高但人看差       | RM 漏洞       | 改 RM/规则，加入人工评估                |
| entropy collapse | 输出单一、过短       | 过度优化        | entropy bonus、调 reward        |
| value loss 不稳    | advantage 噪声大 | critic 学不好  | 调 value lr/clip/normalization |
| 长度偏置             | 越长越容易高分或低分    | reward 未归一  | 长度归一或 shaping                 |

## 面试高频问题

1. **PPO 的 clip 到底 clip 什么？**  
   clip 新旧策略对同一动作的概率比 $\pi_{\text{new}} / \pi_{\text{old}}$，限制策略更新幅度。

2. **为什么不用普通 policy gradient？**  
   普通 PG 每批数据通常只能安全用一次，更新大时不稳定；PPO 用 clipped objective 允许多 epoch minibatch 更新。

3. **RLHF 为什么需要 reference model？**  
   防止 policy 为了 reward 偏离原语言模型太远，保持语言质量和安全边界。

4. **PPO 为什么需要 critic？**  
   critic 估计 value，用于计算 advantage，降低 policy gradient 方差。

5. **PPO 在 LLM 上最大的成本是什么？**  
   在线生成 rollout 和多模型前向/反向，尤其是长序列和大模型下显存、吞吐压力大。

## 参考资料

- [Proximal Policy Optimization Algorithms, Schulman et al., 2017](https://arxiv.org/abs/1707.06347)
- [OpenAI Baselines: Proximal Policy Optimization](https://openai.com/index/openai-baselines-ppo/)
- [Training language models to follow instructions with human feedback, Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)
