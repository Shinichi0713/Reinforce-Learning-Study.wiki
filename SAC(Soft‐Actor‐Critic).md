## はじめに
Soft Actor Critic (SAC) は 確率的方策[*1](https://horomary.hatenablog.com/entry/2020/12/20/115439#f-bb683658)を利用可能にした [DDPG](https://arxiv.org/abs/1509.02971) と実装的には理解することができます。

DDPGはオフポリシー学習に由来するサンプル効率の良さというメリットの一方で、[決定論](http://d.hatena.ne.jp/keyword/%B7%E8%C4%EA%CF%C0)的方策ゆえの探索力の弱さに由来するハイパラ調整の困難さと高次元行動空間の不得手さという課題を抱えていました。そこで、SACはDDPGへSoft-Q学習と確率的方策を導入することによってDDPGの探索の弱さの問題を自然に解決しました。

Soft-Q-learningでは報酬r(s, a)に方策[エントロピー](http://d.hatena.ne.jp/keyword/%A5%A8%A5%F3%A5%C8%A5%ED%A5%D4%A1%BC)項を組み込むことにより、”報酬最大化”も”探索”も目的とすることでQ学習で自然に探索を行うことを可能にします。

## Q学習における探索促進テクニック
方策が局所最適に陥らないために探索と活用（Exploration vs. Exploitation）のバランスをうまくとることは[強化学習](http://d.hatena.ne.jp/keyword/%B6%AF%B2%BD%B3%D8%BD%AC)において重要な課題の一つです。 しかし、もっともシンプルなQ学習では常にQ関数を最大化するアクションを採用する[決定論](http://d.hatena.ne.jp/keyword/%B7%E8%C4%EA%CF%C0)的方策である”**貪欲方策 (Greedy policy)**”を使用するので、探索力の弱さという問題を抱えることとなります。

```math
\pi(a) = argmax_{a}Q(s, a)
```

このQ学習の探索力の弱さを補うためによく使われるアプローチがε-Greedy方策です。この方法は[Deepmind](http://d.hatena.ne.jp/keyword/Deepmind)の[DQN](http://d.hatena.ne.jp/keyword/DQN) (2013)でも使用されています。このアプローチはごく単純で、行動の決定時にεの確率で完全にランダムなアクションを採用し、1-ε の確率で貪欲方策でアクション決定を行うことで貪欲方策を確率的貪欲方策へ拡張し探索力を高めようというものです。

```math
\pi(a \mid s) = \frac{e^{frac{1}{\beta Q(s,a)}}{\sum_{i}\frac{e^{frac{1}{\beta Q(s,a_i)}}
```


