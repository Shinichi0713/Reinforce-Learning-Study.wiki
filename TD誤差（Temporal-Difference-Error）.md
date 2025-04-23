## 概要
TD誤差（Temporal Difference Error）は、強化学習において用いられる概念の一つ  
状態価値関数や行動価値関数の更新において重要な役割を果たすもの  


```math
\begin{aligned}
TD誤差 = R+γV(s′)–V(s) \\
R:即時報酬 \\
s は現在の状態 \\
\end{aligned}
```