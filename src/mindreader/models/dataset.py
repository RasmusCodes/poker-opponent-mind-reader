"""Decision data in array form, ordered by player, then hand (chronological), then decision order.

Every model in this package consumes a ``DecisionSet``. A *step* is one hand of one player (the hidden state is
held fixed within a hand and may change between hands); a *sequence* is all steps of one player.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..bayes.hierarchical import ContextTree
from ..poker.context import FAMILIES, FAMILY_LEGAL, action_group

__all__ = ["DecisionSet", "build_tree", "group_of"]

_GROUP_TABLE = np.array([[action_group(f, a) for a in range(6)] for f in range(len(FAMILIES))], dtype=np.int64)


def group_of(family: np.ndarray, action: np.ndarray) -> np.ndarray:
    return _GROUP_TABLE[np.asarray(family, dtype=np.int64), np.asarray(action, dtype=np.int64)]


def build_tree(paths) -> tuple[ContextTree, np.ndarray]:
    """Context tree from path strings ('FAMILY|street|pressure|pos/mw|texture/depth'); returns (tree, leaf ids)."""
    tree = ContextTree.empty(FAMILIES, FAMILY_LEGAL)
    uniq, inv = np.unique(np.asarray(paths, dtype=object), return_inverse=True)
    leaf_of_uniq = np.array([tree.add_path(str(u).split("|")) for u in uniq], dtype=np.int64)
    return tree, leaf_of_uniq[inv]


@dataclass
class DecisionSet:
    player: np.ndarray
    hand: np.ndarray
    leaf: np.ndarray
    action: np.ndarray
    family: np.ndarray
    legal: np.ndarray
    bucket: np.ndarray
    tree: ContextTree
    names: list = field(default_factory=list)
    t: np.ndarray | None = None
    street: np.ndarray | None = None
    truth: np.ndarray | None = None          # synthetic: (D, 6) true action probabilities
    state: np.ndarray | None = None          # synthetic: true hidden state per decision
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self._steps = None

    def __len__(self) -> int:
        return len(self.action)

    @property
    def n_players(self) -> int:
        return len(self.names) if self.names else int(self.player.max()) + 1

    @classmethod
    def from_frame(cls, df, tree: ContextTree | None = None, sort: bool = True) -> "DecisionSet":
        """From a pandas frame with columns player, hand_key, order, path, action, family, legal, bucket[, t, street]."""
        if sort:
            df = df.sort_values(["player", "hand_key", "order"], kind="stable")
        names, pidx = np.unique(df["player"].to_numpy(), return_inverse=True)
        if tree is None:
            tree, leaf = build_tree(df["path"].to_numpy())
        else:
            leaf = np.array([tree.add_path(p.split("|")) for p in df["path"].to_numpy()], dtype=np.int64)
        get = lambda c, dt: df[c].to_numpy().astype(dt) if c in df else None
        return cls(player=pidx.astype(np.int64), hand=get("hand_key", np.int64), leaf=leaf,
                   action=get("action", np.int64), family=get("family", np.int64),
                   legal=get("legal", np.int64), bucket=get("bucket", np.int64), tree=tree, names=list(names),
                   t=get("t", np.int64), street=get("street", np.int64))

    def subset(self, mask) -> "DecisionSet":
        mask = np.asarray(mask)
        pick = lambda x: None if x is None else x[mask]
        return DecisionSet(player=self.player[mask], hand=self.hand[mask], leaf=self.leaf[mask],
                           action=self.action[mask], family=self.family[mask], legal=self.legal[mask],
                           bucket=self.bucket[mask], tree=self.tree, names=self.names, t=pick(self.t),
                           street=pick(self.street), truth=pick(self.truth), state=pick(self.state),
                           extra={k: v[mask] for k, v in self.extra.items()})

    def steps(self):
        """(step_of_decision, step_player, step_hand, seq_bounds) for the current order."""
        if self._steps is None:
            D = len(self)
            change = np.ones(D, dtype=bool)
            if D > 1:
                change[1:] = (self.player[1:] != self.player[:-1]) | (self.hand[1:] != self.hand[:-1])
            step_of = np.cumsum(change) - 1
            first = np.flatnonzero(change)
            step_player = self.player[first]
            step_hand = self.hand[first]
            seq_change = np.ones(len(first), dtype=bool)
            seq_change[1:] = step_player[1:] != step_player[:-1]
            seq_starts = np.flatnonzero(seq_change)
            bounds = np.append(seq_starts, len(first))
            self._steps = (step_of, step_player, step_hand, bounds)
        return self._steps

    def legal_matrix(self) -> np.ndarray:
        """(D, 6) boolean legal-action mask from the bit field."""
        return ((self.legal[:, None] >> np.arange(6)) & 1).astype(bool)

    def groups(self) -> np.ndarray:
        return group_of(self.family, self.action)
