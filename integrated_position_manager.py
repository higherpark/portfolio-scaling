"""
Integrated Position Scaling and Risk Management Framework
==========================================================

Combines volatility-based stop-loss cutting with return-based position scaling.

Core Hypothesis:
- Positions enter at minimum weight (20bps or 30% of target)
- Scale UP as thesis confirms (stock achieves % of expected return)
- Be at MAX weight for 70% of the return capture window
- Scale DOWN when return profile deteriorates (<10% of initial expected return remaining)
- Integrate with volatility-based cutting rules for downside protection

The asymmetry: underweight while thesis unconfirmed, full weight during capture,
reduce as return asymmetry shifts unfavorably.

Author: Quantitative Research
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable
from enum import Enum
from abc import ABC, abstractmethod
import warnings
from datetime import datetime, timedelta
import json

warnings.filterwarnings('ignore')


# =============================================================================
# ENUMS AND STATE DEFINITIONS
# =============================================================================

class Region(Enum):
    US = "US"
    EUROPE = "EUROPE"
    ASIA = "ASIA"
    EMERGING = "EMERGING"


class PositionSide(Enum):
    LONG = 1
    SHORT = -1


class ScalingState(Enum):
    """Position scaling lifecycle states"""
    INITIAL = "INITIAL"           # Entry at 30% of target
    SCALING_1 = "SCALING_1"       # First scale-up to 65% 
    FULL_WEIGHT = "FULL_WEIGHT"   # At 100% target weight
    PROFIT_TAKE_1 = "PROFIT_TAKE_1"  # First profit-taking reduction
    PROFIT_TAKE_2 = "PROFIT_TAKE_2"  # Second profit-taking reduction
    EXITED = "EXITED"             # Position closed


class ExitReason(Enum):
    """Why a position was closed"""
    STOP_LOSS_FULL = "STOP_LOSS_FULL"      # Volatility-based cutting completed
    PROFIT_TARGET = "PROFIT_TARGET"         # Full profit target achieved
    PROFIT_TAKE_COMPLETE = "PROFIT_TAKE_COMPLETE"  # Profit-taking stages completed
    THESIS_EXPIRED = "THESIS_EXPIRED"       # Investment horizon ended
    MODEL_SIGNAL = "MODEL_SIGNAL"           # Model removed the name


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ScalingParameters:
    """Parameters controlling the scaling behavior"""
    
    # Entry sizing
    initial_weight_pct: float = 0.30      # Start at 30% of target
    min_weight_bps: float = 20.0          # Floor at 20bps regardless of target
    
    # Scale-up thresholds (% of expected return achieved)
    scale_1_return_pct: float = 0.15      # Scale to 65% after 15% of expected return
    scale_2_return_pct: float = 0.30      # Scale to 100% after 30% of expected return
    
    # Target weight stages
    scale_1_weight_pct: float = 0.65      # 65% of target at first scale-up
    scale_2_weight_pct: float = 1.00      # 100% of target at second scale-up
    
    # Profit-taking thresholds (when remaining expected return falls below)
    profit_take_1_threshold: float = 0.10  # Begin reducing when <10% upside remains
    profit_take_2_threshold: float = 0.05  # Second reduction at <5% upside
    
    # Profit-taking reduction sizes
    profit_take_1_reduction: float = 0.33  # Reduce by 33% of current
    profit_take_2_reduction: float = 0.50  # Reduce by 50% of remaining
    
    # Time constraints
    min_days_before_scale: int = 5         # Minimum holding period before scaling
    
    def __post_init__(self):
        assert 0 < self.initial_weight_pct <= 1.0
        assert 0 < self.scale_1_return_pct < self.scale_2_return_pct < 1.0
        assert 0 < self.profit_take_1_threshold


@dataclass
class StopLossParameters:
    """Volatility-adjusted stop-loss parameters per region"""
    region: Region
    cut_levels: List[float] = field(default_factory=lambda: [1.5, 2.0, 2.5])
    
    def __post_init__(self):
        if len(self.cut_levels) != 3:
            raise ValueError("Must specify exactly 3 cut levels")
        if not all(self.cut_levels[i] <= self.cut_levels[i+1] for i in range(2)):
            raise ValueError("Cut levels must be monotonically increasing")


@dataclass
class InvestmentThesis:
    """The investment thesis for a position"""
    expected_return: float           # Annualized expected return (e.g., 0.20 for 20%)
    investment_horizon_days: int     # Expected holding period in days
    target_weight_bps: float         # Target weight in basis points
    entry_volatility: float          # Daily volatility at entry
    downside_scenario: float         # Maximum acceptable drawdown
    
    @property
    def target_weight_decimal(self) -> float:
        return self.target_weight_bps / 10000
    
    @property
    def daily_expected_return(self) -> float:
        return self.expected_return / 252
    
    def expected_return_at_horizon(self) -> float:
        """Expected return over the full horizon"""
        return self.expected_return * (self.investment_horizon_days / 252)


@dataclass 
class BacktestConfig:
    """Master configuration for the integrated backtest"""
    
    num_holdings: int = 250
    initial_portfolio_value: float = 100_000_000  # $100M
    
    # Scaling parameters
    scaling_params: ScalingParameters = field(default_factory=ScalingParameters)
    
    # Regional stop-loss parameters
    region_stop_loss: Dict[Region, StopLossParameters] = field(default_factory=dict)
    
    # Simulation period
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    
    # Volatility calculation
    vol_lookback: int = 20
    
    def __post_init__(self):
        if not self.region_stop_loss:
            self.region_stop_loss = {
                Region.US: StopLossParameters(Region.US, [1.2, 1.8, 2.4]),
                Region.EUROPE: StopLossParameters(Region.EUROPE, [1.5, 2.0, 2.5]),
                Region.ASIA: StopLossParameters(Region.ASIA, [2.0, 2.5, 2.8]),
                Region.EMERGING: StopLossParameters(Region.EMERGING, [2.2, 2.8, 3.2]),
            }


# =============================================================================
# POSITION TRACKING
# =============================================================================

@dataclass
class Position:
    """Tracks a position through its full lifecycle with scaling states"""
    
    symbol: str
    region: Region
    side: PositionSide
    entry_date: pd.Timestamp
    entry_price: float
    thesis: InvestmentThesis
    
    # Current state
    current_price: float = 0.0
    current_weight_pct: float = 0.30      # Current % of target weight held
    scaling_state: ScalingState = ScalingState.INITIAL
    
    # Stop-loss tracking (from volatility model)
    stop_loss_cuts_made: int = 0
    
    # Event history
    scaling_history: List[Dict] = field(default_factory=list)
    stop_loss_history: List[Dict] = field(default_factory=list)
    
    # Exit info
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[ExitReason] = None
    
    def __post_init__(self):
        self.current_price = self.entry_price
        # Record initial entry
        self.scaling_history.append({
            'date': self.entry_date,
            'event': 'ENTRY',
            'state': ScalingState.INITIAL.value,
            'weight_pct': self.current_weight_pct,
            'price': self.entry_price,
            'return_achieved': 0.0
        })
    
    @property
    def is_active(self) -> bool:
        return self.scaling_state != ScalingState.EXITED
    
    @property
    def days_held(self) -> int:
        if hasattr(self, '_current_date'):
            return (self._current_date - self.entry_date).days
        return 0
    
    @property
    def unrealized_return(self) -> float:
        """Current return (signed for direction)"""
        direction = self.side.value
        return direction * (self.current_price / self.entry_price - 1)
    
    @property
    def return_achieved_pct(self) -> float:
        """What % of expected return has been achieved"""
        if self.thesis.expected_return_at_horizon() == 0:
            return 0.0
        return self.unrealized_return / self.thesis.expected_return_at_horizon()
    
    @property
    def remaining_expected_return(self) -> float:
        """Remaining upside relative to initial thesis"""
        return max(0, 1 - self.return_achieved_pct)
    
    @property
    def loss_in_vol_units(self) -> float:
        """Loss measured in volatility units (positive = losing)"""
        if self.thesis.entry_volatility == 0:
            return 0.0
        return -self.unrealized_return / self.thesis.entry_volatility
    
    @property
    def current_weight_bps(self) -> float:
        """Current position weight in bps"""
        return self.thesis.target_weight_bps * self.current_weight_pct
    
    def get_initial_weight(self, scaling_params: ScalingParameters) -> float:
        """Calculate initial weight considering floor"""
        target_initial = self.thesis.target_weight_bps * scaling_params.initial_weight_pct
        return max(target_initial, scaling_params.min_weight_bps)
    
    @property
    def total_pnl(self) -> float:
        """Total P&L considering average weight held"""
        # Simplified: use current weight as proxy
        direction = self.side.value
        weight_decimal = self.current_weight_bps / 10000
        return direction * weight_decimal * (self.current_price / self.entry_price - 1)


# =============================================================================
# SCALING ENGINE
# =============================================================================

class ScalingEngine:
    """
    Manages position scaling based on return achievement.
    
    Logic:
    1. Enter at 30% of target (or 20bps floor)
    2. Scale to 65% after 15% of expected return achieved
    3. Scale to 100% after 30% of expected return achieved
    4. Reduce when remaining expected return < 10% of initial
    """
    
    def __init__(self, params: ScalingParameters):
        self.params = params
    
    def check_scale_up(self, position: Position, 
                       current_date: pd.Timestamp) -> Optional[Tuple[float, ScalingState]]:
        """
        Check if position should scale up.
        Returns: (new_weight_pct, new_state) or None
        """
        
        if not position.is_active:
            return None
        
        # Must be in a scaling-up eligible state
        if position.scaling_state not in [ScalingState.INITIAL, ScalingState.SCALING_1]:
            return None
        
        # Check minimum holding period
        days_held = (current_date - position.entry_date).days
        if days_held < self.params.min_days_before_scale:
            return None
        
        return_pct = position.return_achieved_pct
        
        # Check for second scale-up (to 100%)
        if position.scaling_state == ScalingState.SCALING_1:
            if return_pct >= self.params.scale_2_return_pct:
                return (self.params.scale_2_weight_pct, ScalingState.FULL_WEIGHT)
        
        # Check for first scale-up (to 65%)
        if position.scaling_state == ScalingState.INITIAL:
            if return_pct >= self.params.scale_1_return_pct:
                return (self.params.scale_1_weight_pct, ScalingState.SCALING_1)
        
        return None
    
    def check_profit_take(self, position: Position,
                          current_date: pd.Timestamp) -> Optional[Tuple[float, ScalingState]]:
        """
        Check if position should reduce for profit-taking.
        Returns: (new_weight_pct, new_state) or None
        """
        
        if not position.is_active:
            return None
        
        # Must be at full weight or already in profit-take mode
        if position.scaling_state not in [ScalingState.FULL_WEIGHT, ScalingState.PROFIT_TAKE_1]:
            return None
        
        remaining_return = position.remaining_expected_return
        
        # Check for second profit-take
        if position.scaling_state == ScalingState.PROFIT_TAKE_1:
            if remaining_return <= self.params.profit_take_2_threshold:
                new_weight = position.current_weight_pct * (1 - self.params.profit_take_2_reduction)
                return (new_weight, ScalingState.PROFIT_TAKE_2)
        
        # Check for first profit-take
        if position.scaling_state == ScalingState.FULL_WEIGHT:
            if remaining_return <= self.params.profit_take_1_threshold:
                new_weight = position.current_weight_pct * (1 - self.params.profit_take_1_reduction)
                return (new_weight, ScalingState.PROFIT_TAKE_1)
        
        return None
    
    def execute_scaling(self, position: Position, new_weight_pct: float,
                        new_state: ScalingState, current_date: pd.Timestamp,
                        event_type: str) -> Dict:
        """Execute a scaling event and record it"""
        
        old_weight = position.current_weight_pct
        old_state = position.scaling_state
        
        position.current_weight_pct = new_weight_pct
        position.scaling_state = new_state
        
        record = {
            'date': current_date,
            'event': event_type,
            'old_state': old_state.value,
            'new_state': new_state.value,
            'old_weight_pct': old_weight,
            'new_weight_pct': new_weight_pct,
            'price': position.current_price,
            'return_achieved': position.unrealized_return,
            'return_achieved_pct': position.return_achieved_pct,
            'remaining_expected_return': position.remaining_expected_return
        }
        
        position.scaling_history.append(record)
        return record


# =============================================================================
# STOP-LOSS ENGINE (Volatility-Based)
# =============================================================================

class StopLossEngine:
    """
    Volatility-adjusted stop-loss manager.
    
    Cuts position in 1/3 stages based on loss in volatility units.
    Regional parameters allow different tolerance levels.
    """
    
    def __init__(self, config: BacktestConfig):
        self.config = config
    
    def check_stop_loss(self, position: Position,
                        current_date: pd.Timestamp) -> Optional[int]:
        """
        Check if stop-loss should trigger.
        Returns: cut_number (1, 2, 3) or None
        """
        
        if not position.is_active:
            return None
        
        # Get regional parameters
        region_params = self.config.region_stop_loss[position.region]
        cut_levels = region_params.cut_levels
        
        # Current loss in volatility units
        loss_vol_units = position.loss_in_vol_units
        
        # Only trigger if actually losing
        if loss_vol_units <= 0:
            return None
        
        # Check next cut threshold
        next_cut = position.stop_loss_cuts_made + 1
        
        if next_cut <= 3 and loss_vol_units >= cut_levels[next_cut - 1]:
            return next_cut
        
        return None
    
    def execute_cut(self, position: Position, cut_number: int,
                    current_date: pd.Timestamp) -> Dict:
        """Execute a stop-loss cut"""
        
        old_weight = position.current_weight_pct
        
        # Each cut removes 1/3 of the ORIGINAL target allocation
        # But we track as % of what we currently hold
        weight_reduction = position.current_weight_pct / 3
        position.current_weight_pct -= weight_reduction
        position.stop_loss_cuts_made = cut_number
        
        # If third cut, position is exited
        if cut_number == 3:
            position.scaling_state = ScalingState.EXITED
            position.exit_date = current_date
            position.exit_price = position.current_price
            position.exit_reason = ExitReason.STOP_LOSS_FULL
        
        record = {
            'date': current_date,
            'cut_number': cut_number,
            'price': position.current_price,
            'loss_in_vol_units': position.loss_in_vol_units,
            'old_weight_pct': old_weight,
            'new_weight_pct': position.current_weight_pct,
            'unrealized_return': position.unrealized_return,
            'region': position.region.value
        }
        
        position.stop_loss_history.append(record)
        return record
    
    def get_breakeven_constraint(self, position: Position) -> Dict:
        """
        Calculate the price level where we break even after cutting rules.
        
        Key insight: If we cut 1/3 at each threshold, the realized losses
        must be offset by gains on remaining position.
        """
        
        region_params = self.config.region_stop_loss[position.region]
        vol = position.thesis.entry_volatility
        entry_price = position.entry_price
        direction = position.side.value
        
        # Calculate cut prices
        cut_prices = []
        for level in region_params.cut_levels:
            loss_pct = level * vol
            if position.side == PositionSide.LONG:
                cut_price = entry_price * (1 - loss_pct)
            else:
                cut_price = entry_price * (1 + loss_pct)
            cut_prices.append(cut_price)
        
        # Calculate total loss if all cuts execute
        total_loss = 0
        for i, cut_price in enumerate(cut_prices):
            weight_fraction = 1/3  # Each cut is 1/3 of position
            loss_pct = direction * (cut_price / entry_price - 1)
            total_loss += weight_fraction * loss_pct
        
        return {
            'cut_prices': cut_prices,
            'cut_levels_vol': region_params.cut_levels,
            'max_loss_if_stopped': total_loss,
            'entry_volatility': vol,
            'region': position.region.value
        }


# =============================================================================
# INTEGRATED POSITION MANAGER
# =============================================================================

class IntegratedPositionManager:
    """
    Orchestrates both scaling and stop-loss logic.
    
    Daily processing order:
    1. Update prices
    2. Check stop-loss triggers (risk first)
    3. Check profit-take triggers (lock in gains)
    4. Check scale-up triggers (thesis confirmation)
    5. Check horizon expiry
    """
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.scaling_engine = ScalingEngine(config.scaling_params)
        self.stop_loss_engine = StopLossEngine(config)
        
        self.positions: Dict[str, Position] = {}
        self.event_log: List[Dict] = []
    
    def add_position(self, symbol: str, region: Region, side: PositionSide,
                     entry_date: pd.Timestamp, entry_price: float,
                     thesis: InvestmentThesis) -> Position:
        """Add a new position to the book"""
        
        position = Position(
            symbol=symbol,
            region=region,
            side=side,
            entry_date=entry_date,
            entry_price=entry_price,
            thesis=thesis
        )
        
        # Set initial weight
        initial_weight_pct = self.config.scaling_params.initial_weight_pct
        target_weight_bps = thesis.target_weight_bps
        min_weight_bps = self.config.scaling_params.min_weight_bps
        
        # Check floor
        if target_weight_bps * initial_weight_pct < min_weight_bps:
            position.current_weight_pct = min_weight_bps / target_weight_bps
        else:
            position.current_weight_pct = initial_weight_pct
        
        self.positions[symbol] = position
        
        self.event_log.append({
            'date': entry_date,
            'symbol': symbol,
            'event': 'POSITION_ADDED',
            'weight_bps': position.current_weight_bps,
            'side': side.value,
            'region': region.value
        })
        
        return position
    
    def process_day(self, current_date: pd.Timestamp,
                    prices: Dict[str, float]) -> List[Dict]:
        """
        Process a single day for all positions.
        Returns list of events that occurred.
        """
        
        events = []
        
        for symbol, position in self.positions.items():
            if not position.is_active:
                continue
            
            if symbol not in prices:
                continue
            
            # Update price
            position.current_price = prices[symbol]
            position._current_date = current_date
            
            # 1. Check stop-loss (risk first)
            cut_number = self.stop_loss_engine.check_stop_loss(position, current_date)
            if cut_number:
                event = self.stop_loss_engine.execute_cut(position, cut_number, current_date)
                event['symbol'] = symbol
                event['event_type'] = 'STOP_LOSS_CUT'
                events.append(event)
                self.event_log.append(event)
                
                if position.scaling_state == ScalingState.EXITED:
                    continue  # Position closed
            
            # 2. Check profit-take (lock in gains)
            profit_take = self.scaling_engine.check_profit_take(position, current_date)
            if profit_take:
                new_weight, new_state = profit_take
                event = self.scaling_engine.execute_scaling(
                    position, new_weight, new_state, current_date, 'PROFIT_TAKE'
                )
                event['symbol'] = symbol
                event['event_type'] = 'PROFIT_TAKE'
                events.append(event)
                self.event_log.append(event)
            
            # 3. Check scale-up (thesis confirmation)
            scale_up = self.scaling_engine.check_scale_up(position, current_date)
            if scale_up:
                new_weight, new_state = scale_up
                event = self.scaling_engine.execute_scaling(
                    position, new_weight, new_state, current_date, 'SCALE_UP'
                )
                event['symbol'] = symbol
                event['event_type'] = 'SCALE_UP'
                events.append(event)
                self.event_log.append(event)
            
            # 4. Check horizon expiry
            days_held = (current_date - position.entry_date).days
            if days_held >= position.thesis.investment_horizon_days:
                if position.is_active:
                    position.scaling_state = ScalingState.EXITED
                    position.exit_date = current_date
                    position.exit_price = position.current_price
                    position.exit_reason = ExitReason.THESIS_EXPIRED
                    
                    event = {
                        'date': current_date,
                        'symbol': symbol,
                        'event_type': 'THESIS_EXPIRED',
                        'final_return': position.unrealized_return,
                        'final_weight_pct': position.current_weight_pct
                    }
                    events.append(event)
                    self.event_log.append(event)
        
        return events
    
    def get_portfolio_snapshot(self, current_date: pd.Timestamp) -> Dict:
        """Get current portfolio state"""
        
        active_positions = {s: p for s, p in self.positions.items() if p.is_active}
        
        total_weight_bps = sum(p.current_weight_bps for p in active_positions.values())
        
        by_state = {}
        for state in ScalingState:
            positions_in_state = [p for p in active_positions.values() 
                                  if p.scaling_state == state]
            by_state[state.value] = {
                'count': len(positions_in_state),
                'total_weight_bps': sum(p.current_weight_bps for p in positions_in_state)
            }
        
        by_region = {}
        for region in Region:
            positions_in_region = [p for p in active_positions.values()
                                   if p.region == region]
            by_region[region.value] = {
                'count': len(positions_in_region),
                'total_weight_bps': sum(p.current_weight_bps for p in positions_in_region)
            }
        
        return {
            'date': current_date,
            'active_positions': len(active_positions),
            'total_weight_bps': total_weight_bps,
            'by_scaling_state': by_state,
            'by_region': by_region
        }
    
    def get_position_summary(self) -> pd.DataFrame:
        """Get summary DataFrame of all positions"""
        
        records = []
        for symbol, position in self.positions.items():
            records.append({
                'symbol': symbol,
                'region': position.region.value,
                'side': 'LONG' if position.side == PositionSide.LONG else 'SHORT',
                'entry_date': position.entry_date,
                'entry_price': position.entry_price,
                'current_price': position.current_price,
                'unrealized_return': position.unrealized_return,
                'return_achieved_pct': position.return_achieved_pct,
                'scaling_state': position.scaling_state.value,
                'current_weight_pct': position.current_weight_pct,
                'current_weight_bps': position.current_weight_bps,
                'stop_loss_cuts': position.stop_loss_cuts_made,
                'is_active': position.is_active,
                'exit_reason': position.exit_reason.value if position.exit_reason else None,
                'target_weight_bps': position.thesis.target_weight_bps,
                'expected_return': position.thesis.expected_return,
                'investment_horizon': position.thesis.investment_horizon_days
            })
        
        return pd.DataFrame(records)


# =============================================================================
# BACKTEST ENGINE
# =============================================================================

@dataclass
class BacktestResult:
    """Container for backtest results"""
    
    # Portfolio metrics
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    
    # Scaling metrics
    avg_time_to_full_weight: float
    pct_reached_full_weight: float
    profit_takes_executed: int
    
    # Stop-loss metrics
    total_stop_loss_cuts: int
    positions_stopped_out: int
    avg_loss_at_stopout: float
    
    # Position metrics
    total_positions: int
    avg_holding_period: float
    
    # Time series
    portfolio_values: pd.Series
    daily_returns: pd.Series
    weight_utilization: pd.Series  # Total weight deployed over time
    
    # Detailed logs
    event_log: List[Dict]
    position_summary: pd.DataFrame


class BacktestEngine:
    """
    Runs the integrated backtest simulation.
    """
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.position_manager = IntegratedPositionManager(config)
    
    def run(self, prices: pd.DataFrame, 
            position_entries: List[Dict]) -> BacktestResult:
        """
        Run the backtest.
        
        Args:
            prices: DataFrame with dates as index, symbols as columns
            position_entries: List of dicts with entry parameters
        
        Returns:
            BacktestResult with all metrics
        """
        
        dates = prices.index
        
        # Add initial positions
        for entry in position_entries:
            thesis = InvestmentThesis(
                expected_return=entry['expected_return'],
                investment_horizon_days=entry['horizon_days'],
                target_weight_bps=entry['target_weight_bps'],
                entry_volatility=entry['entry_volatility'],
                downside_scenario=entry.get('downside_scenario', 0.18)
            )
            
            self.position_manager.add_position(
                symbol=entry['symbol'],
                region=Region[entry['region']],
                side=PositionSide.LONG if entry['side'] == 'LONG' else PositionSide.SHORT,
                entry_date=pd.Timestamp(entry['entry_date']),
                entry_price=entry['entry_price'],
                thesis=thesis
            )
        
        # Track portfolio over time
        portfolio_values = []
        weight_utilization = []
        all_events = []
        
        initial_value = self.config.initial_portfolio_value
        current_value = initial_value
        
        for date in dates:
            # Get prices for this day
            day_prices = prices.loc[date].to_dict()
            
            # Process all positions
            events = self.position_manager.process_day(date, day_prices)
            all_events.extend(events)
            
            # Calculate portfolio value (simplified: sum of weighted returns)
            daily_pnl = 0
            total_weight = 0
            
            for symbol, position in self.position_manager.positions.items():
                if position.is_active and symbol in day_prices:
                    weight_decimal = position.current_weight_bps / 10000
                    total_weight += weight_decimal
                    
                    # Daily return contribution
                    if hasattr(position, '_prev_price'):
                        price_return = position.side.value * (day_prices[symbol] / position._prev_price - 1)
                        daily_pnl += weight_decimal * price_return
                    
                    position._prev_price = day_prices[symbol]
            
            current_value *= (1 + daily_pnl)
            portfolio_values.append({'date': date, 'value': current_value})
            weight_utilization.append({'date': date, 'total_weight': total_weight})
        
        # Convert to series
        pv_df = pd.DataFrame(portfolio_values).set_index('date')
        portfolio_series = pv_df['value']
        daily_returns = portfolio_series.pct_change().dropna()
        
        wu_df = pd.DataFrame(weight_utilization).set_index('date')
        weight_series = wu_df['total_weight']
        
        # Calculate metrics
        total_return = (portfolio_series.iloc[-1] / portfolio_series.iloc[0]) - 1
        n_years = len(dates) / 252
        annualized_return = (1 + total_return) ** (1/n_years) - 1
        volatility = daily_returns.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Max drawdown
        rolling_max = portfolio_series.expanding().max()
        drawdowns = portfolio_series / rolling_max - 1
        max_drawdown = drawdowns.min()
        
        # Position summary
        position_df = self.position_manager.get_position_summary()
        
        # Scaling metrics
        full_weight_positions = position_df[
            position_df['scaling_state'].isin(['FULL_WEIGHT', 'PROFIT_TAKE_1', 'PROFIT_TAKE_2', 'EXITED'])
        ]
        pct_reached_full_weight = len(full_weight_positions) / len(position_df) if len(position_df) > 0 else 0
        
        # Stop-loss metrics
        stopped_out = position_df[position_df['exit_reason'] == 'STOP_LOSS_FULL']
        total_cuts = position_df['stop_loss_cuts'].sum()
        
        # Count profit takes
        profit_takes = len([e for e in all_events if e.get('event_type') == 'PROFIT_TAKE'])
        
        # Average holding period
        exited = position_df[~position_df['is_active']]
        
        return BacktestResult(
            total_return=total_return,
            annualized_return=annualized_return,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            avg_time_to_full_weight=0,  # Would need to calculate from events
            pct_reached_full_weight=pct_reached_full_weight,
            profit_takes_executed=profit_takes,
            total_stop_loss_cuts=int(total_cuts),
            positions_stopped_out=len(stopped_out),
            avg_loss_at_stopout=stopped_out['unrealized_return'].mean() if len(stopped_out) > 0 else 0,
            total_positions=len(position_df),
            avg_holding_period=0,  # Would calculate from dates
            portfolio_values=portfolio_series,
            daily_returns=daily_returns,
            weight_utilization=weight_series,
            event_log=all_events,
            position_summary=position_df
        )


# =============================================================================
# DATA GENERATION
# =============================================================================

class SyntheticDataGenerator:
    """Generates realistic synthetic data for testing"""
    
    REGION_PROFILES = {
        Region.US: {'annual_return': 0.08, 'annual_vol': 0.18, 'skew': -0.3},
        Region.EUROPE: {'annual_return': 0.06, 'annual_vol': 0.20, 'skew': -0.2},
        Region.ASIA: {'annual_return': 0.10, 'annual_vol': 0.28, 'skew': -0.4},
        Region.EMERGING: {'annual_return': 0.12, 'annual_vol': 0.32, 'skew': -0.5},
    }
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
    
    def generate_prices(self, n_symbols: int, start_date: str, 
                        end_date: str) -> Tuple[pd.DataFrame, Dict[str, Region]]:
        """Generate synthetic price data"""
        
        dates = pd.date_range(start_date, end_date, freq='B')
        n_days = len(dates)
        
        symbols = [f'SYM_{i:03d}' for i in range(n_symbols)]
        regions = {}
        prices_data = {}
        
        region_list = list(Region)
        region_weights = [0.40, 0.25, 0.20, 0.15]  # US, Europe, Asia, Emerging
        
        for i, symbol in enumerate(symbols):
            # Assign region
            region = self.rng.choice(region_list, p=region_weights)
            regions[symbol] = region
            profile = self.REGION_PROFILES[region]
            
            # Generate returns
            daily_vol = profile['annual_vol'] / np.sqrt(252)
            daily_drift = profile['annual_return'] / 252
            
            # Add some idiosyncratic component
            idio_vol = daily_vol * 0.5
            
            returns = self.rng.normal(daily_drift, daily_vol, n_days)
            returns += self.rng.normal(0, idio_vol, n_days)  # Idiosyncratic
            
            # Add occasional jumps
            jump_prob = 0.02
            jump_mask = self.rng.random(n_days) < jump_prob
            jumps = self.rng.normal(0, daily_vol * 3, n_days) * jump_mask
            returns += jumps
            
            # Convert to prices
            prices = 100 * np.exp(np.cumsum(returns))
            prices_data[symbol] = prices
        
        prices_df = pd.DataFrame(prices_data, index=dates)
        return prices_df, regions
    
    def generate_position_entries(self, symbols: List[str], 
                                  regions: Dict[str, Region],
                                  prices: pd.DataFrame,
                                  n_positions: int) -> List[Dict]:
        """Generate position entry parameters"""
        
        entries = []
        selected_symbols = self.rng.choice(symbols, size=min(n_positions, len(symbols)), 
                                            replace=False)
        
        # Entry dates spread over first 3 months
        entry_window = prices.index[:60]
        
        for symbol in selected_symbols:
            entry_date = self.rng.choice(entry_window)
            entry_price = prices.loc[entry_date, symbol]
            region = regions[symbol]
            
            # Calculate volatility at entry
            vol_window = prices.loc[:entry_date, symbol].tail(20)
            entry_vol = vol_window.pct_change().std()
            
            # Generate thesis parameters based on region
            base_return = self.REGION_PROFILES[region]['annual_return']
            expected_return = base_return + self.rng.uniform(-0.05, 0.15)
            
            # Target weight varies by conviction
            target_weight = self.rng.choice([50, 100, 150, 200, 250, 300], 
                                            p=[0.10, 0.25, 0.30, 0.20, 0.10, 0.05])
            
            entries.append({
                'symbol': symbol,
                'region': region.value,
                'side': self.rng.choice(['LONG', 'SHORT'], p=[0.55, 0.45]),
                'entry_date': entry_date,
                'entry_price': entry_price,
                'expected_return': expected_return,
                'horizon_days': int(self.rng.uniform(180, 365)),
                'target_weight_bps': target_weight,
                'entry_volatility': entry_vol,
                'downside_scenario': 0.18
            })
        
        return entries


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_full_backtest(config: Optional[BacktestConfig] = None,
                      seed: int = 42) -> BacktestResult:
    """Run a complete backtest with synthetic data"""
    
    if config is None:
        config = BacktestConfig()
    
    print("=" * 60)
    print("INTEGRATED SCALING + RISK MANAGEMENT BACKTEST")
    print("=" * 60)
    
    # Generate data
    print("\n📊 Generating synthetic data...")
    generator = SyntheticDataGenerator(seed=seed)
    prices, regions = generator.generate_prices(
        n_symbols=300,
        start_date=config.start_date,
        end_date=config.end_date
    )
    
    print(f"   Generated {len(prices.columns)} symbols over {len(prices)} days")
    
    # Generate position entries
    entries = generator.generate_position_entries(
        symbols=list(prices.columns),
        regions=regions,
        prices=prices,
        n_positions=config.num_holdings
    )
    
    print(f"   Created {len(entries)} position entries")
    
    # Run backtest
    print("\n🚀 Running backtest...")
    engine = BacktestEngine(config)
    result = engine.run(prices, entries)
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    print(f"\n📈 Performance Metrics:")
    print(f"   Total Return:      {result.total_return:.2%}")
    print(f"   Annualized Return: {result.annualized_return:.2%}")
    print(f"   Volatility:        {result.volatility:.2%}")
    print(f"   Sharpe Ratio:      {result.sharpe_ratio:.2f}")
    print(f"   Max Drawdown:      {result.max_drawdown:.2%}")
    
    print(f"\n📊 Scaling Metrics:")
    print(f"   Positions Reached Full Weight: {result.pct_reached_full_weight:.1%}")
    print(f"   Profit-Takes Executed:         {result.profit_takes_executed}")
    
    print(f"\n🛡️ Risk Management Metrics:")
    print(f"   Total Stop-Loss Cuts:   {result.total_stop_loss_cuts}")
    print(f"   Positions Stopped Out:  {result.positions_stopped_out}")
    print(f"   Avg Loss at Stop-Out:   {result.avg_loss_at_stopout:.2%}")
    
    print(f"\n📋 Position Metrics:")
    print(f"   Total Positions: {result.total_positions}")
    
    return result


if __name__ == "__main__":
    result = run_full_backtest()
