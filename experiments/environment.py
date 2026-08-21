from typing import Literal, overload
import math
import numpy as np
from .util import sample_bernoulli

__all__ = [
    'Env',
    'SPSAMFEnv',
    'StochasticSPSAMFEnv'
]

# MARK: ==basic environment==


class Env:
    """
    An environment to run the algorithms

    Parameters
    ----------
    means: list[float]
        The base means
    rng: np.random.Generator
        The random number generator to use.

    Attributes
    ----------
    means: list[float]
        The base means
    algorithm: Literal['top']
        The algorithm to use for the arms.
    pull_history: list[int]
        The history of the arms pulled.
    regret_history: list[float] 
        The history of the regret.
    rng: np.random.Generator
        The random number generator that is used.
    """

    def __init__(self, means: list[float], rng: np.random.Generator):
        self.means = means
        self.pull_history = []
        self.regret_history = []
        self.regret = 0
        self.rng = rng
        self.top = max(self.means)

    def pull_arm(self, arm: int):
        """
        Pull the selected arm, using a bernoulli distribution with the
        mean of the arm as the probability of success.

        Parameters
        ----------
        arm: int
            The arm to pull.

        Returns
        -------
        float
            The reward from the arm.
        """
        self.pull_history.append(arm)
        self.regret += self.top - self.means[arm]
        self.regret_history.append(self.regret)
        return sample_bernoulli(self.means[arm], self.rng)

# MARK: ==Stochastic env==


class StochasticSPSAMFEnv(Env):
    """
    A Stochastic SP+SAMF environment

    Parameters
    ----------
    means: list[float]
        The means for each arm
    top_means: list[float]
        The top means for each arm
    eps: float
        The error interval to use
    rng: np.random.Generator
        The random number generator to use for the environment
    strategy: 'optimal' | 'underbid' | 'overbid'
        The strategy for the arms to follow
    amount: float
        The amount to overbid or underbid by

    Attributes
    ----------
    means: list[float]
        The means for each arm
    top_means: list[float]
        The top means for each arm
    strategy: 'optimal' | 'underbid' | 'overbid'
        The strategy for the arms to follow
    amount: float
        The amount to overbid or underbid by
    pull_history: list[int]
        The history of the arms pulled.
    arm_utility_history: list[list[float]]
        The history of the utilities for each arm.
    arm_utility: list[float]
        The arms' utilities
    mprime: float
        The second highest mean for the arms.
    regret: float
        The regret of the platform.
    regret_history: list[float]
        The history of the regret of the platform.
    eps: float
        The confidence interval in use.

    Raises
    ------
    AssertionError when you pass both 'optimal' and a value, or when
    the strategy is invalid.
    """

    # MARK: __init__

    @overload
    def __init__(self, means: list[float], top_means: list[float], eps,
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['underbid'] | Literal['overbid'],
                 amount: float):
        ...

    @overload
    def __init__(self, means: list[float], top_means: list[float], eps,
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['optimal']):
        ...

    def __init__(self, means: list[float], top_means: list[float], eps,
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['optimal'] | Literal['underbid']
                 | Literal['overbid'], amount: float | None = None):
        # must be one of the three choices
        assert (strategy in ('optimal', 'underbid', 'overbid'))
        # cannot be both optimal strategy and give amount.
        breakpoint()
        assert not ((strategy == 'optimal') and amount)
        super().__init__(means, rng)
        self.top_means = top_means
        self.strategy = strategy
        self.strategy_arm = strategy_arm
        self.arm_utility_history: list[list[float]] = [[0] * len(self.means)]
        self.arm_utility = [0.] * len(self.means)
        self.amount = amount
        self.mprime = sorted(self.top_means)[-2]
        self.use_means: list[float] = []
        self.bid_means: list[float] = []
        self.bids = None
        self.eps = eps
        self.top = max(self.top_means)
        self.init_means()

    # MARK: init_means

    def init_means(self):
        # TODO: uses "i" as top means although i is an index
        # TODO: results in use_means as [1, 2, 3, etc.]
        if self.strategy == 'optimal' or self.strategy == 'overbid':
            assert self.strategy == 'optimal' or self.amount
            self.bid_means = self.top_means.copy()
        elif self.strategy == 'underbid':
            assert self.amount
            for i in range(len(self.top_means)):
                if i == self.strategy_arm:
                    self.bid_means.append(self.top_means[i] - self.amount)
                else:
                    self.bid_means.append(self.top_means[i])
        self.bids = self.get_bids()
        mprime = sorted(self.bids)[-2]
        if self.strategy == 'optimal' or self.strategy == 'underbid' and self.amount:
            assert self.strategy == 'optimal' or self.amount
            for i in range(len(self.top_means)):
                if self.bids[i] <= mprime:
                    self.use_means.append(self.top_means[i])
                else:
                    self.use_means.append(
                        min(mprime + math.log(len(self.means)),
                            self.top_means[i]))
        elif self.strategy == 'overbid':
            assert self.amount
            for i in range(len(self.top_means)):
                if i == self.strategy_arm:
                    if self.bids[i] <= mprime:
                        self.use_means.append(
                            max(self.top_means[i] - self.amount, 0))
                    else:
                        self.use_means.append(
                            max(min(mprime + math.log(len(self.means)),
                                self.top_means[i]) - self.amount, 0))
                else:
                    if self.bids[i] <= mprime:
                        self.use_means.append(self.top_means[i])
                    else:
                        self.use_means.append(
                            min(mprime + math.log(len(self.means)),
                                self.top_means[i]))

    # MARK: get_bids

    def get_bids(self) -> list[float]:
        """
        Get the bids for all of the arms.

        Returns
        -------
        A list containing the floats for the bids
        """
        if self.bids is not None:
            return self.bids
        l = []
        pulls_per_arm = max(1, math.ceil(2 / (self.eps ** 2)))

        for arm_idx, _ in enumerate(self.bid_means):
            sum = 0
            for _ in range(pulls_per_arm):
                sum += self.pull_arm_for_bid(arm_idx)
            l.append(sum / pulls_per_arm)

        return l

    # MARK: pull arm for bid
    def pull_arm_for_bid(self, arm: int) -> Literal[0] | Literal[1]:
        """
        Pull the selected arm for bidding.

        Parameters
        ----------
        arm: int
            which arm to pull

        Returns
        -------
        The result of the pull
        """
        self.arm_utility[arm] += 1
        self.arm_utility[arm] -= self.bid_means[arm] - self.means[arm]
        self.arm_utility_history.append(self.arm_utility)
        self.pull_history.append(arm)
        self.regret += self.top - self.bid_means[arm]
        self.regret_history.append(self.regret)
        return sample_bernoulli(self.bid_means[arm], self.rng)

    # MARK: Pull arm

    def pull_arm(self, arm: int) -> Literal[0] | Literal[1]:
        """
        Pull the selected arm

        Parameters
        ----------
        arm: (int)
            Which arm to pull

        Returns
        -------
        The result of the pull
        """
        self.arm_utility[arm] += 1
        self.arm_utility[arm] -= self.use_means[arm] - self.means[arm]
        self.arm_utility_history.append(self.arm_utility)
        self.pull_history.append(arm)
        self.regret += self.top - self.use_means[arm]
        self.regret_history.append(self.regret)
        return sample_bernoulli(self.use_means[arm], self.rng)

    # MARK: give rewards

    def give_rewards(self, means: list[float], rho: float, blocked: list[int],
                     total_steps: int):
        """
        Run the reward phase of the SP+SAMF algorithm.

        Parameters
        ----------
        means: list[float]
            The calculated empirical means.
        rho: float
            The value of rho.
        blocked: list[int]
            The list of blocked arms to not pull at all.
        """
        mult = math.log(total_steps)**(rho + 3)
        for i in range(len(self.means)):
            if i in blocked:
                continue
            else:
                for _ in range(max(0, round(mult * means[i]))):
                    self.pull_arm_reward(i)

    def pull_arm_reward(self, arm: int) -> Literal[0]:
        self.regret += self.top
        self.regret_history.append(self.regret)
        self.arm_utility[arm] += self.means[arm]
        self.arm_utility_history.append(self.arm_utility)
        return 0

# MARK: ==old environment==


class SPSAMFEnv(StochasticSPSAMFEnv):
    """
    An SP+SAMF environment. This environment runs the original SP+SAMF
    algorithm in a noisy environment.

    Parameters
    ----------
    means: list[float]
        The means for each arm
    top_means: list[float]
        The top means for each arm
    rng: np.random.Generator
        The random number generator to use for the environment
    strategy: 'optimal' | 'underbid' | 'overbid'
        The strategy for the arms to follow
    amount: float
        The amount to overbid or underbid by

    Attributes
    ----------
    means: list[float]
        The means for each arm
    top_means: list[float]
        The top means for each arm
    strategy: 'optimal' | 'underbid' | 'overbid'
        The strategy for the arms to follow
    amount: float
        The amount to overbid or underbid by
    pull_history: list[int]
        The history of the arms pulled.
    arm_utility_history: list[list[float]]
        The history of the utilities for each arm.
    arm_utility: list[float]
        The arms' utilities
    mprime: float
        The second highest mean for the arms.
    regret: float
        The regret of the platform.
    regret_history: list[float]
        The history of the regret of the platform.

    Raises
    ------
    AssertionError when you pass both 'optimal' and a value, or when the 
    strategy is invalid.
    """

    # MARK: __init__
    @overload
    def __init__(self, means: list[float], top_means: list[float],
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['underbid'] | Literal['overbid'],
                 amount: float):
        ...

    @overload
    def __init__(self, means: list[float], top_means: list[float],
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['optimal']):
        ...

    def __init__(self, means: list[float], top_means: list[float],
                 rng: np.random.Generator, strategy_arm: int,
                 strategy: Literal['optimal'] | Literal['underbid'] |
                 Literal['overbid'],
                 amount: float | None = None):
        super().__init__(means, top_means, 0, rng, strategy_arm, strategy,  # pyright: ignore[reportArgumentType]
                         amount)  # pyright: ignore[reportArgumentType]

    # MARK: get_bids

    def get_bids(self) -> list[float]:
        """
        Get the bids for all of the arms.

        Returns
        -------
        A list containing the floats for the bids
        """
        if self.bids is not None:
            return self.bids
        l = []
        for arm in range(len(self.means)):
            l.append(self.pull_arm_for_bid(arm))
        return l
