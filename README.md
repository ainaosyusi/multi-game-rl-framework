# Multi-Game RL Framework

複数カードゲーム対応の汎用強化学習フレームワーク

## 対応ゲーム

- **ポーカー** (Texas Hold'em NLH)
- **大富豪** (Daifugo)
- **UNO**
- **麻雀** (Riichi Mahjong)

## 特徴

- **Gymnasium準拠**: OpenAI Gymnasium互換のEnv API
- **高速実行**: ゲームエンジンはRustで実装
- **モジュラー設計**: ゲーム・エージェント・学習を独立して差し替え可能
- **分散学習対応**: Ray による並列学習

## インストール

```bash
pip install mgrl
```

## クイックスタート

```python
import gymnasium as gym
import mgrl

# 環境作成
env = gym.make("mgrl/Daifugo-4p-v0")

obs, info = env.reset()
while True:
    action_mask = env.action_mask()
    action = env.action_space.sample(mask=action_mask)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## ドキュメント

- [アーキテクチャ設計書](docs/architecture.md)

## ライセンス

MIT License
