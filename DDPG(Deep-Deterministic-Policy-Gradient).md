## 概要
DDPGは連続行動空間を制御するための強化学習アルゴリズムです。
Actor-Criticなフレームワークで行動価値と方策を学習します。
ですが、方策勾配法を用いないという、変わった手法で学習を行います。
DPGに深層学習を適用した手法です。

論文原文:[Deterministic Policy Gradient Algorithms](https://proceedings.mlr.press/v32/silver14.pdf)

## 従来技術との比較
方策勾配法では方策の出力は、エージェントが行動する確率です。
連続行動空間では、これを確率分布に拡張することで、連続値を実現していた。
DPGでは確率分布ではなく直接値を出力します。
ということで確率的な方策ではなく、決定論的な方策ということになります。

## 更新式の違い
### Q学習の更新式

Q学習では、行動価値関数 \( Q(s_t, a_t) \) を次のように最大化します：

\[
Q(s_t, a_t) = \mathbb{E}_{s_{t+1}}\left[ r(s_t) + \gamma \max_{a_{t+1}} Q(s_{t+1}, a_{t+1}) \right]
\]

- \(\mathbb{E}_{s_{t+1}}\)：次状態 \( s_{t+1} \) に対する期待値
- \(\max_{a_{t+1}} Q(s_{t+1}, a_{t+1})\)：次に取りうるアクションの中で最大の行動価値

---

### DPG（Deterministic Policy Gradient）での近似

DPGでは、アクションがノンポリシー（決定論的方策）\( a = \mu(s) \) となるため、  
Q値の最大化部分は次のように近似されます：

\[
\max_{a} Q(s, a) \approx Q(s, \mu(s))
\]

## DDPGのモデル

Actor-Criticモデルなので、別々のモデルが存在します。

- Actor: 状態からアクションを出力
- Critc: 状態とアクションを入力→行動価値関数を出力

![image](https://github.com/user-attachments/assets/f4ca3ff5-65e2-42a7-870d-ff8d5511498a)


