# Multi-Game RL Framework アーキテクチャ設計書

## 概要

複数カードゲーム（大富豪、UNO、麻雀、ポーカー）に対応した汎用強化学習フレームワーク。
既存の`poker-ai-project`の設計パターンを継承・拡張し、ゲーム間で共通のインターフェースを提供する。

### 設計原則

1. **ゲーム非依存の抽象化**: コアロジックはゲーム固有の詳細から独立
2. **Gymnasium準拠**: OpenAI Gymnasium互換のEnv APIを全ゲームで提供
3. **パフォーマンス優先**: ゲームエンジンはRustで実装、Python APIで利用
4. **モジュラー設計**: 各コンポーネントは独立して差し替え可能
5. **拡張性**: 新規ゲーム追加が容易なプラグインアーキテクチャ

---

## ディレクトリ構造

```
multi-game-rl-framework/
├── Cargo.toml                      # Rustワークスペース定義
├── pyproject.toml                  # Python パッケージ定義
│
├── core/                           # Rust コアライブラリ
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs                  # ライブラリエントリ
│       ├── traits/                 # 共通トレイト定義
│       │   ├── mod.rs
│       │   ├── game.rs            # Game トレイト
│       │   ├── player.rs          # Player トレイト
│       │   ├── action.rs          # Action トレイト
│       │   └── state.rs           # State トレイト
│       ├── cards/                  # カード基盤
│       │   ├── mod.rs
│       │   ├── deck.rs            # デッキ抽象化
│       │   ├── card.rs            # カード表現
│       │   └── hand.rs            # 手札管理
│       └── utils/                  # ユーティリティ
│           ├── rng.rs             # 高速乱数生成
│           └── bitboard.rs        # ビットボード演算
│
├── games/                          # ゲーム固有実装 (Rust)
│   ├── poker/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── game.rs            # ポーカーゲームロジック
│   │       ├── evaluator.rs       # ハンド評価
│   │       └── variants/          # バリアント（NLH, PLO等）
│   ├── daifugo/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── game.rs            # 大富豪ゲームロジック
│   │       ├── rules.rs           # ルールセット（地域差対応）
│   │       └── combinations.rs    # 出せるカード組み合わせ
│   ├── uno/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── game.rs            # UNOゲームロジック
│   │       └── cards.rs           # 特殊カード処理
│   └── mahjong/
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── game.rs            # 麻雀ゲームロジック
│           ├── tiles.rs           # 牌表現
│           ├── yaku.rs            # 役判定
│           └── shanten.rs         # 向聴数計算
│
├── bindings/                       # Python バインディング (PyO3)
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs                 # PyO3 メインモジュール
│       ├── env.rs                 # Gymnasium Env 基底クラス
│       ├── poker_env.rs           # PokerEnv
│       ├── daifugo_env.rs         # DaifugoEnv
│       ├── uno_env.rs             # UnoEnv
│       └── mahjong_env.rs         # MahjongEnv
│
├── mgrl/                           # Python パッケージ
│   ├── __init__.py
│   ├── envs/                      # Gymnasium環境
│   │   ├── __init__.py
│   │   ├── base.py               # BaseMultiAgentEnv
│   │   ├── poker.py              # PokerEnv wrapper
│   │   ├── daifugo.py            # DaifugoEnv wrapper
│   │   ├── uno.py                # UnoEnv wrapper
│   │   └── mahjong.py            # MahjongEnv wrapper
│   ├── agents/                    # エージェント実装
│   │   ├── __init__.py
│   │   ├── base.py               # BaseAgent
│   │   ├── random.py             # RandomAgent
│   │   ├── rule_based.py         # RuleBasedAgent
│   │   ├── ppo.py                # PPOAgent
│   │   ├── dqn.py                # DQNAgent
│   │   └── cfr.py                # CFRAgent
│   ├── features/                  # 特徴抽出
│   │   ├── __init__.py
│   │   ├── base.py               # BaseFeatureExtractor
│   │   ├── poker_features.py
│   │   ├── daifugo_features.py
│   │   ├── uno_features.py
│   │   └── mahjong_features.py
│   ├── networks/                  # ニューラルネット
│   │   ├── __init__.py
│   │   ├── mlp.py                # MLP
│   │   ├── actor_critic.py       # Actor-Critic
│   │   └── attention.py          # Transformer系
│   ├── training/                  # 学習システム
│   │   ├── __init__.py
│   │   ├── trainer.py            # 汎用Trainer
│   │   ├── self_play.py          # 自己対戦
│   │   ├── population.py         # 集団学習 (PBT)
│   │   └── distributed.py        # 分散学習 (Ray)
│   ├── evaluation/                # 評価・分析
│   │   ├── __init__.py
│   │   ├── tournament.py         # トーナメント
│   │   ├── elo.py                # ELOレーティング
│   │   └── metrics.py            # 各種メトリクス
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # 設定管理
│       ├── logging.py            # ロギング
│       └── visualization.py      # 可視化
│
├── configs/                        # 設定ファイル
│   ├── poker/
│   │   ├── nlh_6max.yaml
│   │   └── nlh_hu.yaml
│   ├── daifugo/
│   │   └── standard.yaml
│   ├── uno/
│   │   └── standard.yaml
│   └── mahjong/
│       ├── riichi.yaml
│       └── sanma.yaml
│
├── examples/                       # サンプルコード
│   ├── quick_start.py
│   ├── train_ppo.py
│   ├── train_cfr.py
│   ├── tournament.py
│   └── custom_game.py
│
├── tests/                          # テスト
│   ├── rust/
│   └── python/
│
└── docs/                           # ドキュメント
    ├── architecture.md            # このファイル
    ├── api_reference.md
    └── tutorials/
```

---

## コア抽象化レイヤー

### 1. Game トレイト (Rust)

```rust
// core/src/traits/game.rs

/// ゲームの基本トレイト
pub trait Game: Clone + Send + Sync {
    /// ゲーム固有の設定型
    type Config: GameConfig;
    /// 状態型
    type State: GameState;
    /// アクション型
    type Action: GameAction;
    /// 観測型（各プレイヤーから見える情報）
    type Observation;

    /// 新規ゲームを開始
    fn new(config: Self::Config) -> Self;

    /// ゲームをリセット
    fn reset(&mut self, seed: Option<u64>) -> Vec<Self::Observation>;

    /// アクションを実行
    fn step(&mut self, action: Self::Action) -> StepResult<Self::Observation>;

    /// 現在のプレイヤーを取得
    fn current_player(&self) -> PlayerId;

    /// 有効なアクションのマスクを取得
    fn action_mask(&self) -> Vec<bool>;

    /// ゲームが終了したか
    fn is_terminal(&self) -> bool;

    /// 各プレイヤーの報酬を取得（終了時）
    fn rewards(&self) -> Vec<f32>;

    /// プレイヤー数
    fn num_players(&self) -> usize;

    /// アクション空間のサイズ
    fn num_actions(&self) -> usize;

    /// 観測空間の次元
    fn observation_shape(&self) -> Vec<usize>;
}

/// ステップ結果
pub struct StepResult<O> {
    pub observations: Vec<O>,      // 各プレイヤーの観測
    pub rewards: Vec<f32>,         // 各プレイヤーの報酬
    pub terminated: bool,          // ゲーム終了
    pub truncated: bool,           // 打ち切り
    pub info: HashMap<String, Value>,
}
```

### 2. GameState トレイト

```rust
// core/src/traits/state.rs

/// ゲーム状態の基本トレイト
pub trait GameState: Clone + Send + Sync {
    /// 状態をシリアライズ（学習用）
    fn to_tensor(&self) -> Vec<f32>;

    /// 状態のハッシュ（CFR用のインフォセット識別）
    fn info_state_string(&self, player: PlayerId) -> String;

    /// 公開情報のみの状態
    fn public_state(&self) -> Self;
}
```

### 3. GameAction トレイト

```rust
// core/src/traits/action.rs

/// アクションの基本トレイト
pub trait GameAction: Clone + Copy + Send + Sync + Eq + Hash {
    /// アクションIDへの変換
    fn to_id(&self) -> usize;

    /// アクションIDからの変換
    fn from_id(id: usize) -> Option<Self>;

    /// 人間可読な文字列
    fn to_string(&self) -> String;
}
```

---

## Gymnasium互換インターフェース

### 1. BaseMultiAgentEnv (Python)

```python
# mgrl/envs/base.py

from typing import Any, Dict, List, Optional, Tuple, TypeVar
from abc import ABC, abstractmethod
import gymnasium as gym
from gymnasium import spaces
import numpy as np

ObsType = TypeVar("ObsType")
ActType = TypeVar("ActType")

class BaseMultiAgentEnv(gym.Env, ABC):
    """
    マルチエージェント対応のGymnasium環境基底クラス

    PettingZoo互換のインターフェースも提供
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"]}

    def __init__(
        self,
        num_players: int,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.num_players = num_players
        self.render_mode = render_mode
        self._current_player: int = 0

    @property
    @abstractmethod
    def observation_space(self) -> spaces.Space:
        """観測空間"""
        pass

    @property
    @abstractmethod
    def action_space(self) -> spaces.Space:
        """アクション空間"""
        pass

    @abstractmethod
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ObsType, Dict[str, Any]]:
        """
        環境をリセット

        Returns:
            observation: 現在プレイヤーの観測
            info: 追加情報（全プレイヤーの観測含む）
        """
        pass

    @abstractmethod
    def step(
        self,
        action: ActType
    ) -> Tuple[ObsType, float, bool, bool, Dict[str, Any]]:
        """
        アクションを実行

        Returns:
            observation: 次のプレイヤーの観測
            reward: 現在プレイヤーの報酬
            terminated: ゲーム終了フラグ
            truncated: 打ち切りフラグ
            info: 追加情報
        """
        pass

    @property
    def current_player(self) -> int:
        """現在の行動プレイヤー"""
        return self._current_player

    @abstractmethod
    def action_mask(self) -> np.ndarray:
        """
        有効アクションのマスク

        Returns:
            mask: shape=(num_actions,), dtype=bool
        """
        pass

    def get_observation(self, player: int) -> ObsType:
        """
        特定プレイヤーの観測を取得
        """
        raise NotImplementedError

    # === PettingZoo AEC API 互換 ===

    @property
    def agents(self) -> List[str]:
        """アクティブなエージェントのリスト"""
        return [f"player_{i}" for i in range(self.num_players)]

    @property
    def possible_agents(self) -> List[str]:
        """全エージェントのリスト"""
        return self.agents

    def observe(self, agent: str) -> ObsType:
        """PettingZoo互換: 特定エージェントの観測"""
        player_id = int(agent.split("_")[1])
        return self.get_observation(player_id)

    @property
    def agent_selection(self) -> str:
        """PettingZoo互換: 現在のエージェント"""
        return f"player_{self._current_player}"
```

### 2. 環境登録

```python
# mgrl/envs/__init__.py

from gymnasium.envs.registration import register

# ポーカー環境
register(
    id="mgrl/Poker-NLH-6max-v0",
    entry_point="mgrl.envs.poker:PokerEnv",
    kwargs={"variant": "nlh", "num_players": 6},
)

register(
    id="mgrl/Poker-NLH-HU-v0",
    entry_point="mgrl.envs.poker:PokerEnv",
    kwargs={"variant": "nlh", "num_players": 2},
)

# 大富豪環境
register(
    id="mgrl/Daifugo-4p-v0",
    entry_point="mgrl.envs.daifugo:DaifugoEnv",
    kwargs={"num_players": 4},
)

# UNO環境
register(
    id="mgrl/Uno-4p-v0",
    entry_point="mgrl.envs.uno:UnoEnv",
    kwargs={"num_players": 4},
)

# 麻雀環境
register(
    id="mgrl/Mahjong-Riichi-v0",
    entry_point="mgrl.envs.mahjong:MahjongEnv",
    kwargs={"variant": "riichi"},
)
```

---

## ゲーム固有実装

### 1. 大富豪 (Daifugo)

```rust
// games/daifugo/src/game.rs

use mgrl_core::traits::*;

/// 大富豪のルール設定
#[derive(Clone, Debug)]
pub struct DaifugoConfig {
    pub num_players: usize,           // 3-8人
    pub use_joker: bool,              // ジョーカー使用
    pub revolution: bool,             // 革命ルール
    pub eight_stop: bool,             // 8切り
    pub forbidden_agari: bool,        // 禁止上がり（ジョーカー/2上がり禁止）
    pub stairs: bool,                 // 階段ルール
    pub back: bool,                   // 都落ちルール
    pub tax: TaxRule,                 // カード交換ルール
}

#[derive(Clone, Copy, Debug)]
pub enum TaxRule {
    None,
    Standard,      // 大富豪↔大貧民: 2枚、富豪↔貧民: 1枚
    Custom(u8, u8),
}

/// 大富豪のアクション
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DaifugoAction {
    Pass,
    Play(CardCombination),
}

/// カード組み合わせ
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CardCombination {
    Single(Card),                     // 単騎
    Pair(Card, Card),                // ペア
    Triple(Card, Card, Card),        // トリプル
    Quad(Card, Card, Card, Card),    // 4枚
    Sequence(SequenceType),          // 階段
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SequenceType {
    pub start_rank: u8,
    pub length: u8,
    pub suit: Suit,
    pub width: u8,   // 1=単騎階段, 2=ペア階段, etc.
}

/// 大富豪の状態
pub struct DaifugoState {
    pub hands: Vec<Hand>,             // 各プレイヤーの手札
    pub current_player: PlayerId,
    pub last_play: Option<CardCombination>,
    pub last_player: Option<PlayerId>,
    pub consecutive_passes: usize,
    pub is_revolution: bool,
    pub rankings: Vec<Option<Rank>>,  // 上がり順位
    pub phase: GamePhase,
}

pub enum GamePhase {
    TaxExchange,    // カード交換フェーズ
    Playing,        // プレイフェーズ
    Finished,
}

impl Game for DaifugoGame {
    type Config = DaifugoConfig;
    type State = DaifugoState;
    type Action = DaifugoAction;
    type Observation = DaifugoObservation;

    // ... 実装
}
```

### 2. UNO

```rust
// games/uno/src/game.rs

/// UNOの設定
#[derive(Clone, Debug)]
pub struct UnoConfig {
    pub num_players: usize,           // 2-10人
    pub initial_hand_size: usize,     // 通常7枚
    pub draw_stack: bool,             // Draw2/4の累積ルール
    pub seven_zero: bool,             // 7で交換、0で回転
    pub challenge_draw4: bool,        // Draw4チャレンジルール
    pub jump_in: bool,                // 割り込みルール
}

/// UNOカード
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnoCard {
    Number { color: Color, value: u8 },  // 0-9
    Skip { color: Color },
    Reverse { color: Color },
    DrawTwo { color: Color },
    Wild,
    WildDrawFour,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    Red,
    Yellow,
    Green,
    Blue,
}

/// UNOのアクション
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnoAction {
    PlayCard { card_index: usize, wild_color: Option<Color> },
    Draw,
    Pass,  // ドロー後のパス
    CallUno,
    ChallengeDrawFour,
}
```

### 3. 麻雀

```rust
// games/mahjong/src/game.rs

/// 麻雀の設定
#[derive(Clone, Debug)]
pub struct MahjongConfig {
    pub variant: MahjongVariant,
    pub num_players: usize,           // 4 or 3 (三麻)
    pub red_dora: bool,               // 赤ドラ
    pub open_tanyao: bool,            // 食いタン
    pub double_ron: bool,             // ダブロン
}

#[derive(Clone, Copy, Debug)]
pub enum MahjongVariant {
    Riichi,       // 日本リーチ麻雀
    Sanma,        // 三人麻雀
    HongKong,     // 香港麻雀
}

/// 牌
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tile {
    Man(u8),      // 萬子 1-9
    Pin(u8),      // 筒子 1-9
    Sou(u8),      // 索子 1-9
    Wind(Wind),   // 風牌
    Dragon(Dragon), // 三元牌
}

/// 麻雀のアクション
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MahjongAction {
    Discard(Tile),
    Chi(Tile, Tile),  // チー（食う2枚を指定）
    Pon,
    Kan(KanType),
    Riichi,
    Tsumo,
    Ron,
    Pass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KanType {
    Ankan,   // 暗槓
    Minkan,  // 明槓
    Kakan,   // 加槓
}
```

---

## RL/AIコンポーネント

### 1. BaseAgent

```python
# mgrl/agents/base.py

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np

class BaseAgent(ABC):
    """エージェントの基底クラス"""

    def __init__(self, name: str = "BaseAgent"):
        self.name = name
        self._training = True

    @abstractmethod
    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """
        アクションを選択

        Args:
            observation: 現在の観測
            action_mask: 有効アクションのマスク
            deterministic: 決定的に選択するか（評価時）

        Returns:
            選択されたアクションのID
        """
        pass

    def observe_result(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ) -> None:
        """
        アクション結果を観測（学習用）
        """
        pass

    def train(self) -> Dict[str, float]:
        """
        学習ステップを実行

        Returns:
            学習メトリクス
        """
        return {}

    def save(self, path: str) -> None:
        """モデルを保存"""
        pass

    def load(self, path: str) -> None:
        """モデルを読み込み"""
        pass

    @property
    def training(self) -> bool:
        return self._training

    def set_training(self, mode: bool) -> None:
        self._training = mode
```

### 2. PPOAgent

```python
# mgrl/agents/ppo.py

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from .base import BaseAgent
from ..networks import ActorCriticNetwork

@dataclass
class PPOConfig:
    hidden_dims: List[int] = (256, 256)
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coeff: float = 0.01
    value_coeff: float = 0.5
    max_grad_norm: float = 0.5
    batch_size: int = 64
    n_epochs: int = 4
    buffer_size: int = 2048

class PPOAgent(BaseAgent):
    """
    Proximal Policy Optimization エージェント

    マスク付きアクション空間に対応
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: Optional[PPOConfig] = None,
        device: str = "auto",
    ):
        super().__init__(name="PPO")
        self.config = config or PPOConfig()
        self.device = self._get_device(device)

        self.network = ActorCriticNetwork(
            input_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=self.config.hidden_dims,
        ).to(self.device)

        self.optimizer = torch.optim.Adam([
            {"params": self.network.actor.parameters(), "lr": self.config.lr_actor},
            {"params": self.network.critic.parameters(), "lr": self.config.lr_critic},
        ])

        self.buffer = RolloutBuffer(self.config.buffer_size)

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            mask_tensor = torch.BoolTensor(action_mask).unsqueeze(0).to(self.device)

            logits, value = self.network(obs_tensor)

            # マスク適用（無効アクションを-inf）
            masked_logits = logits.masked_fill(~mask_tensor, float('-inf'))

            if deterministic:
                action = masked_logits.argmax(dim=-1).item()
            else:
                probs = torch.softmax(masked_logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()

        return action

    # ... 学習ロジック
```

### 3. CFRAgent

```python
# mgrl/agents/cfr.py

from abc import ABC
from typing import Dict, List, Optional
import numpy as np
from collections import defaultdict

from .base import BaseAgent

class CFRAgent(BaseAgent):
    """
    Counterfactual Regret Minimization エージェント

    不完全情報ゲーム向け
    """

    def __init__(
        self,
        num_actions: int,
        discount_factor: float = 1.0,  # CFR+用
        use_linear_cfr: bool = False,
        use_deep_cfr: bool = False,
    ):
        super().__init__(name="CFR")
        self.num_actions = num_actions
        self.discount_factor = discount_factor
        self.use_linear_cfr = use_linear_cfr
        self.use_deep_cfr = use_deep_cfr

        # 情報集合ごとの累積後悔と累積戦略
        self.regret_sum: Dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(num_actions)
        )
        self.strategy_sum: Dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(num_actions)
        )

        self.iteration = 0

    def get_strategy(
        self,
        info_state: str,
        action_mask: np.ndarray,
    ) -> np.ndarray:
        """
        現在の情報集合での戦略を取得（Regret Matching）
        """
        regrets = self.regret_sum[info_state]

        # 正の後悔のみ使用
        positive_regrets = np.maximum(regrets, 0) * action_mask

        normalizing_sum = positive_regrets.sum()
        if normalizing_sum > 0:
            strategy = positive_regrets / normalizing_sum
        else:
            # 正の後悔がなければ均等分布
            num_valid = action_mask.sum()
            strategy = action_mask / num_valid if num_valid > 0 else action_mask

        return strategy

    def get_average_strategy(
        self,
        info_state: str,
        action_mask: np.ndarray,
    ) -> np.ndarray:
        """
        平均戦略を取得（ナッシュ均衡近似）
        """
        strategy_sum = self.strategy_sum[info_state] * action_mask
        normalizing_sum = strategy_sum.sum()

        if normalizing_sum > 0:
            return strategy_sum / normalizing_sum
        else:
            num_valid = action_mask.sum()
            return action_mask / num_valid if num_valid > 0 else action_mask

    def select_action(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        # 観測から情報集合文字列を生成
        info_state = self._observation_to_info_state(observation)

        if deterministic or not self._training:
            strategy = self.get_average_strategy(info_state, action_mask)
        else:
            strategy = self.get_strategy(info_state, action_mask)

        if deterministic:
            return np.argmax(strategy)
        else:
            return np.random.choice(len(strategy), p=strategy)

    def update_regrets(
        self,
        info_state: str,
        action: int,
        action_mask: np.ndarray,
        action_utilities: np.ndarray,
        reach_probability: float,
    ) -> None:
        """
        後悔値を更新
        """
        strategy = self.get_strategy(info_state, action_mask)

        # 期待効用
        expected_utility = (strategy * action_utilities).sum()

        # 各アクションの後悔
        regrets = action_utilities - expected_utility

        # 累積後悔を更新
        if self.use_linear_cfr:
            # Linear CFR: 後のイテレーションを重視
            weight = self.iteration
        else:
            weight = 1.0

        self.regret_sum[info_state] += regrets * reach_probability * weight

        # CFR+: 負の累積後悔を0にクリップ
        if self.discount_factor < 1.0:
            self.regret_sum[info_state] = np.maximum(
                self.regret_sum[info_state], 0
            )

        # 累積戦略を更新
        self.strategy_sum[info_state] += strategy * reach_probability * weight
```

### 4. 分散学習

```python
# mgrl/training/distributed.py

import ray
from typing import Dict, List, Optional, Type
from dataclasses import dataclass
import numpy as np

from ..agents.base import BaseAgent
from ..envs.base import BaseMultiAgentEnv

@dataclass
class DistributedConfig:
    num_workers: int = 4
    rollout_length: int = 128
    batch_size: int = 256
    sync_interval: int = 10

@ray.remote
class RolloutWorker:
    """並列ロールアウト収集ワーカー"""

    def __init__(
        self,
        env_cls: Type[BaseMultiAgentEnv],
        env_kwargs: Dict,
        agent_cls: Type[BaseAgent],
        agent_kwargs: Dict,
        worker_id: int,
    ):
        self.env = env_cls(**env_kwargs)
        self.agent = agent_cls(**agent_kwargs)
        self.worker_id = worker_id

    def collect_rollout(
        self,
        weights: Optional[Dict] = None,
        num_steps: int = 128,
    ) -> Dict:
        """
        指定ステップ数のロールアウトを収集
        """
        if weights is not None:
            self.agent.load_state_dict(weights)

        observations = []
        actions = []
        rewards = []
        dones = []
        action_masks = []

        obs, info = self.env.reset()

        for _ in range(num_steps):
            mask = self.env.action_mask()
            action = self.agent.select_action(obs, mask)

            observations.append(obs)
            actions.append(action)
            action_masks.append(mask)

            obs, reward, terminated, truncated, info = self.env.step(action)

            rewards.append(reward)
            dones.append(terminated or truncated)

            if terminated or truncated:
                obs, info = self.env.reset()

        return {
            "observations": np.array(observations),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "dones": np.array(dones),
            "action_masks": np.array(action_masks),
        }

class DistributedTrainer:
    """分散学習トレーナー"""

    def __init__(
        self,
        env_cls: Type[BaseMultiAgentEnv],
        env_kwargs: Dict,
        agent_cls: Type[BaseAgent],
        agent_kwargs: Dict,
        config: Optional[DistributedConfig] = None,
    ):
        self.config = config or DistributedConfig()

        ray.init(ignore_reinit_error=True)

        # 中央エージェント
        self.central_agent = agent_cls(**agent_kwargs)

        # ワーカー作成
        self.workers = [
            RolloutWorker.remote(
                env_cls, env_kwargs,
                agent_cls, agent_kwargs,
                worker_id=i,
            )
            for i in range(self.config.num_workers)
        ]

    def train_step(self) -> Dict[str, float]:
        """
        1トレーニングステップを実行
        """
        # 全ワーカーから並列にロールアウト収集
        weights = self.central_agent.get_state_dict()
        futures = [
            worker.collect_rollout.remote(
                weights=weights,
                num_steps=self.config.rollout_length,
            )
            for worker in self.workers
        ]

        rollouts = ray.get(futures)

        # ロールアウトを結合
        combined = self._combine_rollouts(rollouts)

        # 中央エージェントで学習
        metrics = self.central_agent.train_on_batch(combined)

        return metrics
```

---

## 特徴抽出システム

### 1. 基底クラス

```python
# mgrl/features/base.py

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np

class BaseFeatureExtractor(ABC):
    """特徴抽出の基底クラス"""

    @abstractmethod
    def extract(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        観測から特徴ベクトルを抽出
        """
        pass

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """特徴ベクトルの次元数"""
        pass

    @property
    def feature_names(self) -> list[str]:
        """特徴の名前リスト（デバッグ用）"""
        return [f"feature_{i}" for i in range(self.feature_dim)]
```

### 2. ゲーム固有の特徴抽出

```python
# mgrl/features/daifugo_features.py

import numpy as np
from typing import Dict, Any
from .base import BaseFeatureExtractor

class DaifugoFeatureExtractor(BaseFeatureExtractor):
    """大富豪の特徴抽出"""

    def __init__(self, include_opponent_info: bool = True):
        self.include_opponent_info = include_opponent_info

    @property
    def feature_dim(self) -> int:
        base_dim = (
            54 +     # 手札（52枚 + ジョーカー2枚）one-hot
            54 +     # 場に出たカード
            15 +     # 現在の場のカード種別・枚数
            8 +      # 各プレイヤーの残り枚数
            8 +      # 各プレイヤーの順位
            4        # ゲーム状態（革命、8切り等）
        )
        if self.include_opponent_info:
            base_dim += 8 * 10  # 各対戦相手の統計
        return base_dim

    def extract(self, observation: Dict[str, Any]) -> np.ndarray:
        features = []

        # 手札のエンコーディング
        hand_encoding = self._encode_hand(observation["hand"])
        features.append(hand_encoding)

        # 場に出たカードの履歴
        played_encoding = self._encode_played_cards(observation["played_cards"])
        features.append(played_encoding)

        # 現在の場の状態
        field_encoding = self._encode_field(observation["current_field"])
        features.append(field_encoding)

        # 各プレイヤーの残り枚数
        remaining = np.array(observation["cards_remaining"]) / 13.0  # 正規化
        features.append(remaining)

        # ゲーム状態
        game_state = np.array([
            float(observation["is_revolution"]),
            float(observation["is_eight_stop"]),
            observation["consecutive_passes"] / 7.0,
            observation["current_round"] / 10.0,
        ])
        features.append(game_state)

        return np.concatenate(features)

    def _encode_hand(self, hand: list) -> np.ndarray:
        encoding = np.zeros(54)
        for card in hand:
            encoding[card.id] = 1.0
        return encoding

    # ... 他のエンコーディングメソッド
```

---

## 評価システム

### 1. トーナメント

```python
# mgrl/evaluation/tournament.py

from typing import Dict, List, Type, Optional
from dataclasses import dataclass, field
import numpy as np
from itertools import combinations

from ..agents.base import BaseAgent
from ..envs.base import BaseMultiAgentEnv
from .elo import EloRating

@dataclass
class TournamentConfig:
    num_rounds: int = 100
    games_per_match: int = 10
    use_elo: bool = True
    initial_elo: float = 1500.0

@dataclass
class MatchResult:
    agent1_name: str
    agent2_name: str
    agent1_wins: int
    agent2_wins: int
    draws: int
    agent1_total_reward: float
    agent2_total_reward: float

class Tournament:
    """エージェント間のトーナメント評価"""

    def __init__(
        self,
        env: BaseMultiAgentEnv,
        agents: Dict[str, BaseAgent],
        config: Optional[TournamentConfig] = None,
    ):
        self.env = env
        self.agents = agents
        self.config = config or TournamentConfig()

        if self.config.use_elo:
            self.elo = EloRating(
                initial_rating=self.config.initial_elo
            )
            for name in agents.keys():
                self.elo.add_player(name)

        self.results: List[MatchResult] = []

    def run_match(
        self,
        agent1_name: str,
        agent2_name: str,
        num_games: int,
    ) -> MatchResult:
        """2エージェント間の対戦を実行"""
        agent1 = self.agents[agent1_name]
        agent2 = self.agents[agent2_name]

        agent1.set_training(False)
        agent2.set_training(False)

        wins1, wins2, draws = 0, 0, 0
        total_reward1, total_reward2 = 0.0, 0.0

        for game_idx in range(num_games):
            # 先手後手を交互に
            if game_idx % 2 == 0:
                players = [agent1, agent2]
                order = [0, 1]
            else:
                players = [agent2, agent1]
                order = [1, 0]

            rewards = self._play_game(players)

            total_reward1 += rewards[order[0]]
            total_reward2 += rewards[order[1]]

            if rewards[order[0]] > rewards[order[1]]:
                wins1 += 1
            elif rewards[order[1]] > rewards[order[0]]:
                wins2 += 1
            else:
                draws += 1

        result = MatchResult(
            agent1_name=agent1_name,
            agent2_name=agent2_name,
            agent1_wins=wins1,
            agent2_wins=wins2,
            draws=draws,
            agent1_total_reward=total_reward1,
            agent2_total_reward=total_reward2,
        )

        # ELO更新
        if self.config.use_elo:
            self.elo.update_ratings(
                agent1_name, agent2_name,
                wins1, wins2, draws,
            )

        self.results.append(result)
        return result

    def run_round_robin(self) -> Dict[str, float]:
        """総当たり戦を実行"""
        agent_names = list(self.agents.keys())

        for a1, a2 in combinations(agent_names, 2):
            self.run_match(a1, a2, self.config.games_per_match)

        return self.get_standings()

    def get_standings(self) -> Dict[str, float]:
        """順位表を取得"""
        if self.config.use_elo:
            return self.elo.get_ratings()
        else:
            # 勝率ベースの順位
            wins = {name: 0 for name in self.agents}
            games = {name: 0 for name in self.agents}

            for result in self.results:
                wins[result.agent1_name] += result.agent1_wins
                wins[result.agent2_name] += result.agent2_wins
                games[result.agent1_name] += result.agent1_wins + result.agent2_wins + result.draws
                games[result.agent2_name] += result.agent1_wins + result.agent2_wins + result.draws

            return {
                name: wins[name] / max(games[name], 1)
                for name in self.agents
            }
```

---

## 使用例

### クイックスタート

```python
# examples/quick_start.py

import gymnasium as gym
import mgrl

# 環境作成
env = gym.make("mgrl/Daifugo-4p-v0")

# ランダムエージェントでプレイ
obs, info = env.reset()

for _ in range(1000):
    action_mask = env.action_mask()
    valid_actions = [i for i, valid in enumerate(action_mask) if valid]
    action = random.choice(valid_actions)

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        print(f"Game finished! Rewards: {info['final_rewards']}")
        obs, info = env.reset()
```

### PPO学習

```python
# examples/train_ppo.py

import gymnasium as gym
from mgrl.agents import PPOAgent, PPOConfig
from mgrl.training import SelfPlayTrainer

# 環境
env = gym.make("mgrl/Poker-NLH-HU-v0")

# エージェント
config = PPOConfig(
    hidden_dims=[256, 256],
    lr_actor=3e-4,
    entropy_coeff=0.02,
)
agent = PPOAgent(
    observation_dim=env.observation_space.shape[0],
    action_dim=env.action_space.n,
    config=config,
)

# 自己対戦トレーナー
trainer = SelfPlayTrainer(
    env=env,
    agent=agent,
    opponent_update_interval=1000,
)

# 学習
for iteration in range(10000):
    metrics = trainer.train_step()

    if iteration % 100 == 0:
        print(f"Iteration {iteration}: {metrics}")
```

---

## 拡張ガイド

### 新しいゲームの追加

1. **Rustでゲームロジックを実装**
   - `games/<game_name>/`に新規クレートを作成
   - `Game`トレイトを実装

2. **PyO3バインディングを追加**
   - `bindings/src/<game_name>_env.rs`を作成
   - Python環境クラスを定義

3. **Python環境ラッパーを作成**
   - `mgrl/envs/<game_name>.py`を作成
   - `BaseMultiAgentEnv`を継承

4. **特徴抽出器を実装**
   - `mgrl/features/<game_name>_features.py`を作成

5. **設定ファイルを追加**
   - `configs/<game_name>/`にYAML設定を作成

6. **テストを追加**
   - 環境の動作確認テスト
   - ルール正確性テスト

---

## パフォーマンス目標

| ゲーム | 目標速度 (games/sec) | 備考 |
|--------|---------------------|------|
| ポーカー (HU) | 1,500,000+ | 既存実装の継承 |
| 大富豪 (4人) | 500,000+ | 組み合わせ列挙が重い |
| UNO (4人) | 1,000,000+ | 比較的シンプル |
| 麻雀 (4人) | 100,000+ | 向聴数計算が重い |

---

## ロードマップ

### Phase 1: コア基盤
- [ ] Rust共通トレイト定義
- [ ] Gymnasium基底クラス
- [ ] ポーカー環境（既存移植）

### Phase 2: ゲーム実装
- [ ] 大富豪
- [ ] UNO
- [ ] 麻雀

### Phase 3: RLコンポーネント
- [ ] PPOエージェント
- [ ] CFRエージェント
- [ ] 分散学習

### Phase 4: 評価・ツール
- [ ] トーナメントシステム
- [ ] 可視化ツール
- [ ] ドキュメント整備
