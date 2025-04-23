## 概要
TD誤差（Temporal Difference Error）は、強化学習において用いられる概念の一つ  
状態価値関数や行動価値関数の更新において重要な役割を果たすもの  

__価値関数の数式__  
```math
\begin{aligned}
TD誤差 = R+γV(s')–V(s) \\
R:即時報酬 \\
s:現在の状態 \\
s':次の状態 \\
V(s):状態sでの価値関数の見積もり \\
γ: 割引率 \\
\end{aligned}
```

TD誤差は、強化学習のアルゴリズムにおいて、価値関数の更新に使用されている。  
状態や行動の価値の見積もりを改善するために役立てられている。  

```python
import numpy as np

# エージェントの移動可能な状態を定義
num_states = 5

# 初期の状態価値関数をランダムに設定
V = np.random.rand(num_states)

# 割引率
gamma = 0.9

# エピソード内での遷移と報酬
transitions = [(0, 1), (1, 2), (2, 3), (3, 4)]
rewards = [1, 2, 3, 4]

# TD誤差の計算と状態価値関数の更新
for transition, reward in zip(transitions, rewards):
    state, next_state = transition
    td_error = reward + gamma * V[next_state] - V[state]
    V[state] += 0.1 * td_error  # 学習率を0.1とする

print("Updated state values:", V)
```
## 応用例
TD学習、Q学習、SARSAなどのアルゴリズムで利用  
モンテカルロ法と同じように環境のモデルを知らなくても、エピソードを進めていくことで学習することが出来る。  
エピソード終端での収益を待つのではなく、動的計画法のようにブートストラップを用いて(=次の状態の推定値を用いて)価値関数の更新を行います。  
直近の価値関数の推定値を用いるTD法をTD(0)法  


