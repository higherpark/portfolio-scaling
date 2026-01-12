"""
Optimization and Scenario Analysis Framework
=============================================

Tools for optimizing scaling parameters and running scenario analysis
on the integrated position management model.

Key optimization dimensions:
1. Entry weight (20-40 bps floor, 25-40% of target)
2. Scale-up thresholds (% of expected return to trigger)
3. Profit-take thresholds (remaining expected return)
4. Regional stop-loss parameters

Author: Quantitative Research
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Callable
from enum import Enum
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json

from integrated_position_manager import (
    BacktestConfig, ScalingParameters, StopLossParameters,
    BacktestEngine, SyntheticDataGenerator, Region, BacktestResult
)


# =============================================================================
# PARAMETER SPACE DEFINITIONS
# =============================================================================

@dataclass
class ParameterBounds:
    """Bounds for optimization parameters"""
    
    # Entry sizing
    initial_weight_pct: Tuple[float, float] = (0.25, 0.40)
    min_weight_bps: Tuple[float, float] = (15.0, 30.0)
    
    # Scale-up thresholds
    scale_1_return_pct: Tuple[float, float] = (0.10, 0.25)
    scale_2_return_pct: Tuple[float, float] = (0.25, 0.45)
    
    # Profit-take thresholds
    profit_take_1_threshold: Tuple[float, float] = (0.05, 0.15)
    profit_take_2_threshold: Tuple[float, float] = (0.02, 0.08)


@dataclass
class OptimizationResult:
    """Results from an optimization run"""
    
    best_params: Dict
    best_sharpe: float
    best_result: BacktestResult
    all_results: List[Dict]
    iterations: int
    convergence_history: List[float]


# =============================================================================
# OPTIMIZER
# =============================================================================

class ScalingOptimizer:
    """
    Optimizes scaling parameters to maximize risk-adjusted returns.
    
    Objective: Maximize Sharpe Ratio while maintaining:
    - Acceptable drawdown limits
    - Minimum win rate
    - Reasonable turnover
    """
    
    def __init__(self, base_config: BacktestConfig, seed: int = 42):
        self.base_config = base_config
        self.seed = seed
        
        # Generate fixed price data for fair comparison
        self.generator = SyntheticDataGenerator(seed=seed)
        self.prices, self.regions = self.generator.generate_prices(
            n_symbols=300,
            start_date=base_config.start_date,
            end_date=base_config.end_date
        )
        
        # Cache entries for consistency
        self._entries_cache = None
    
    def _get_entries(self) -> List[Dict]:
        """Get cached position entries"""
        if self._entries_cache is None:
            self._entries_cache = self.generator.generate_position_entries(
                symbols=list(self.prices.columns),
                regions=self.regions,
                prices=self.prices,
                n_positions=self.base_config.num_holdings
            )
        return self._entries_cache
    
    def _create_config(self, params: Dict) -> BacktestConfig:
        """Create config from parameter dict"""
        
        scaling_params = ScalingParameters(
            initial_weight_pct=params.get('initial_weight_pct', 0.30),
            min_weight_bps=params.get('min_weight_bps', 20.0),
            scale_1_return_pct=params.get('scale_1_return_pct', 0.15),
            scale_2_return_pct=params.get('scale_2_return_pct', 0.30),
            profit_take_1_threshold=params.get('profit_take_1_threshold', 0.10),
            profit_take_2_threshold=params.get('profit_take_2_threshold', 0.05),
        )
        
        config = BacktestConfig(
            num_holdings=self.base_config.num_holdings,
            initial_portfolio_value=self.base_config.initial_portfolio_value,
            scaling_params=scaling_params,
            region_stop_loss=self.base_config.region_stop_loss,
            start_date=self.base_config.start_date,
            end_date=self.base_config.end_date,
        )
        
        return config
    
    def _evaluate(self, params: Dict) -> Tuple[float, BacktestResult]:
        """Evaluate a parameter set"""
        
        try:
            config = self._create_config(params)
            engine = BacktestEngine(config)
            result = engine.run(self.prices.copy(), self._get_entries())
            
            # Objective: Sharpe with penalties
            sharpe = result.sharpe_ratio
            
            # Penalty for excessive drawdown
            if result.max_drawdown < -0.15:
                sharpe *= (1 + result.max_drawdown / 0.15)
            
            # Penalty for too many stop-outs
            stopout_rate = result.positions_stopped_out / result.total_positions
            if stopout_rate > 0.30:
                sharpe *= (1 - (stopout_rate - 0.30))
            
            return sharpe, result
            
        except Exception as e:
            print(f"Error evaluating params: {e}")
            return -999, None
    
    def grid_search(self, param_grid: Dict[str, List], 
                    verbose: bool = True) -> OptimizationResult:
        """
        Exhaustive grid search over parameter combinations.
        
        Args:
            param_grid: Dict mapping param names to lists of values
            verbose: Print progress
        """
        
        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = list(itertools.product(*values))
        
        if verbose:
            print(f"🔍 Grid Search: {len(combinations)} combinations")
        
        all_results = []
        best_sharpe = -np.inf
        best_params = None
        best_result = None
        convergence = []
        
        for i, combo in enumerate(combinations):
            params = dict(zip(keys, combo))
            
            # Validate constraint: scale_1 < scale_2
            if params.get('scale_1_return_pct', 0) >= params.get('scale_2_return_pct', 1):
                continue
            
            # Validate constraint: profit_take_2 < profit_take_1
            if params.get('profit_take_2_threshold', 0) >= params.get('profit_take_1_threshold', 1):
                continue
            
            sharpe, result = self._evaluate(params)
            
            all_results.append({
                'params': params,
                'sharpe': sharpe,
                'total_return': result.total_return if result else None,
                'max_drawdown': result.max_drawdown if result else None,
                'profit_takes': result.profit_takes_executed if result else None,
                'stopouts': result.positions_stopped_out if result else None,
            })
            
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = params
                best_result = result
            
            convergence.append(best_sharpe)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"   Iteration {i+1}/{len(combinations)}: Best Sharpe = {best_sharpe:.3f}")
        
        return OptimizationResult(
            best_params=best_params,
            best_sharpe=best_sharpe,
            best_result=best_result,
            all_results=all_results,
            iterations=len(combinations),
            convergence_history=convergence
        )
    
    def random_search(self, bounds: ParameterBounds, 
                      n_iterations: int = 100,
                      verbose: bool = True) -> OptimizationResult:
        """
        Random search with constraint handling.
        
        Args:
            bounds: Parameter bounds
            n_iterations: Number of random samples
            verbose: Print progress
        """
        
        rng = np.random.default_rng(self.seed + 1)
        
        if verbose:
            print(f"🎲 Random Search: {n_iterations} iterations")
        
        all_results = []
        best_sharpe = -np.inf
        best_params = None
        best_result = None
        convergence = []
        
        for i in range(n_iterations):
            # Sample parameters
            params = {
                'initial_weight_pct': rng.uniform(*bounds.initial_weight_pct),
                'min_weight_bps': rng.uniform(*bounds.min_weight_bps),
                'scale_1_return_pct': rng.uniform(*bounds.scale_1_return_pct),
                'scale_2_return_pct': rng.uniform(*bounds.scale_2_return_pct),
                'profit_take_1_threshold': rng.uniform(*bounds.profit_take_1_threshold),
                'profit_take_2_threshold': rng.uniform(*bounds.profit_take_2_threshold),
            }
            
            # Enforce constraints
            if params['scale_1_return_pct'] >= params['scale_2_return_pct']:
                params['scale_2_return_pct'] = params['scale_1_return_pct'] + 0.05
            
            if params['profit_take_2_threshold'] >= params['profit_take_1_threshold']:
                params['profit_take_2_threshold'] = params['profit_take_1_threshold'] * 0.5
            
            sharpe, result = self._evaluate(params)
            
            all_results.append({
                'iteration': i,
                'params': params,
                'sharpe': sharpe,
                'total_return': result.total_return if result else None,
                'max_drawdown': result.max_drawdown if result else None,
            })
            
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = params.copy()
                best_result = result
            
            convergence.append(best_sharpe)
            
            if verbose and (i + 1) % 20 == 0:
                print(f"   Iteration {i+1}/{n_iterations}: Best Sharpe = {best_sharpe:.3f}")
        
        return OptimizationResult(
            best_params=best_params,
            best_sharpe=best_sharpe,
            best_result=best_result,
            all_results=all_results,
            iterations=n_iterations,
            convergence_history=convergence
        )


# =============================================================================
# SCENARIO ANALYSIS
# =============================================================================

class ScenarioAnalyzer:
    """
    Runs scenario analysis to understand parameter sensitivity.
    """
    
    def __init__(self, base_config: BacktestConfig, seed: int = 42):
        self.base_config = base_config
        self.seed = seed
        
        # Generate data
        self.generator = SyntheticDataGenerator(seed=seed)
        self.prices, self.regions = self.generator.generate_prices(
            n_symbols=300,
            start_date=base_config.start_date,
            end_date=base_config.end_date
        )
        self.entries = self.generator.generate_position_entries(
            symbols=list(self.prices.columns),
            regions=self.regions,
            prices=self.prices,
            n_positions=base_config.num_holdings
        )
    
    def compare_strategies(self) -> pd.DataFrame:
        """Compare different scaling strategies"""
        
        strategies = {
            'Aggressive Entry (40%)': ScalingParameters(
                initial_weight_pct=0.40,
                min_weight_bps=25.0,
                scale_1_return_pct=0.10,
                scale_2_return_pct=0.20,
            ),
            'Conservative Entry (25%)': ScalingParameters(
                initial_weight_pct=0.25,
                min_weight_bps=15.0,
                scale_1_return_pct=0.20,
                scale_2_return_pct=0.40,
            ),
            'Base Case (30%)': ScalingParameters(
                initial_weight_pct=0.30,
                min_weight_bps=20.0,
                scale_1_return_pct=0.15,
                scale_2_return_pct=0.30,
            ),
            'Quick Scale (10%/20%)': ScalingParameters(
                initial_weight_pct=0.30,
                min_weight_bps=20.0,
                scale_1_return_pct=0.10,
                scale_2_return_pct=0.20,
            ),
            'Slow Scale (25%/50%)': ScalingParameters(
                initial_weight_pct=0.30,
                min_weight_bps=20.0,
                scale_1_return_pct=0.25,
                scale_2_return_pct=0.50,
            ),
            'No Scaling (100% entry)': ScalingParameters(
                initial_weight_pct=1.00,
                min_weight_bps=10.0,
                scale_1_return_pct=0.01,  # Immediately scale
                scale_2_return_pct=0.02,
            ),
        }
        
        results = []
        
        for name, scaling_params in strategies.items():
            print(f"Running: {name}")
            
            config = BacktestConfig(
                num_holdings=self.base_config.num_holdings,
                initial_portfolio_value=self.base_config.initial_portfolio_value,
                scaling_params=scaling_params,
                region_stop_loss=self.base_config.region_stop_loss,
                start_date=self.base_config.start_date,
                end_date=self.base_config.end_date,
            )
            
            engine = BacktestEngine(config)
            result = engine.run(self.prices.copy(), self.entries.copy())
            
            results.append({
                'Strategy': name,
                'Total Return': result.total_return,
                'Ann. Return': result.annualized_return,
                'Volatility': result.volatility,
                'Sharpe': result.sharpe_ratio,
                'Max DD': result.max_drawdown,
                '% Full Weight': result.pct_reached_full_weight,
                'Profit Takes': result.profit_takes_executed,
                'Stop-Outs': result.positions_stopped_out,
                'Stop-Loss Cuts': result.total_stop_loss_cuts,
            })
        
        return pd.DataFrame(results)
    
    def sensitivity_analysis(self, param_name: str,
                            values: List[float]) -> pd.DataFrame:
        """
        Analyze sensitivity to a single parameter.
        
        Args:
            param_name: Name of parameter to vary
            values: List of values to test
        """
        
        results = []
        
        for value in values:
            params = {param_name: value}
            
            # Build scaling params
            scaling_dict = asdict(self.base_config.scaling_params)
            scaling_dict[param_name] = value
            
            # Handle constraints
            if param_name == 'scale_1_return_pct':
                scaling_dict['scale_2_return_pct'] = max(
                    scaling_dict['scale_2_return_pct'],
                    value + 0.10
                )
            
            scaling_params = ScalingParameters(**scaling_dict)
            
            config = BacktestConfig(
                num_holdings=self.base_config.num_holdings,
                initial_portfolio_value=self.base_config.initial_portfolio_value,
                scaling_params=scaling_params,
                region_stop_loss=self.base_config.region_stop_loss,
                start_date=self.base_config.start_date,
                end_date=self.base_config.end_date,
            )
            
            engine = BacktestEngine(config)
            result = engine.run(self.prices.copy(), self.entries.copy())
            
            results.append({
                param_name: value,
                'Sharpe': result.sharpe_ratio,
                'Total Return': result.total_return,
                'Max DD': result.max_drawdown,
                'Stop-Outs': result.positions_stopped_out,
            })
        
        return pd.DataFrame(results)


# =============================================================================
# BREAKEVEN ANALYSIS
# =============================================================================

def analyze_breakeven_protection(config: BacktestConfig) -> pd.DataFrame:
    """
    Analyze how the integrated system protects capital.
    
    Key question: Given our scaling rules and stop-loss rules,
    what is the expected loss if a position fails?
    """
    
    results = []
    
    for region in Region:
        stop_params = config.region_stop_loss[region]
        scaling_params = config.scaling_params
        
        # Assume 20% annual vol (daily ~1.26%)
        daily_vol = 0.20 / np.sqrt(252)
        
        # Calculate cut prices for a $100 stock
        entry_price = 100
        
        for cut_idx, cut_level in enumerate(stop_params.cut_levels):
            cut_price = entry_price * (1 - cut_level * daily_vol)
            loss_at_cut = (cut_price / entry_price - 1)
            
            # Weight at each cut depends on scaling state
            # Worst case: still at initial weight when first cut happens
            if cut_idx == 0:
                weight_at_cut = scaling_params.initial_weight_pct
            elif cut_idx == 1:
                weight_at_cut = scaling_params.initial_weight_pct * (2/3)
            else:
                weight_at_cut = scaling_params.initial_weight_pct * (1/3)
            
            results.append({
                'Region': region.value,
                'Cut': cut_idx + 1,
                'Vol Threshold': cut_level,
                'Cut Price': cut_price,
                'Loss at Cut (%)': loss_at_cut * 100,
                'Weight at Cut (% of target)': weight_at_cut * 100,
                'Portfolio Impact (bps)': loss_at_cut * weight_at_cut * 10000 * 0.01  # For 100bps position
            })
    
    return pd.DataFrame(results)


# =============================================================================
# MAIN
# =============================================================================

def run_optimization_suite(n_iterations: int = 50) -> Dict:
    """Run full optimization and analysis suite"""
    
    print("=" * 70)
    print("SCALING PARAMETER OPTIMIZATION SUITE")
    print("=" * 70)
    
    config = BacktestConfig()
    
    # 1. Strategy comparison
    print("\n📊 STRATEGY COMPARISON")
    print("-" * 40)
    
    analyzer = ScenarioAnalyzer(config)
    strategy_comparison = analyzer.compare_strategies()
    print(strategy_comparison.to_string(index=False))
    
    # 2. Parameter optimization
    print("\n\n🔧 PARAMETER OPTIMIZATION")
    print("-" * 40)
    
    optimizer = ScalingOptimizer(config)
    bounds = ParameterBounds()
    opt_result = optimizer.random_search(bounds, n_iterations=n_iterations)
    
    print(f"\n✨ Best Parameters Found:")
    for key, value in opt_result.best_params.items():
        print(f"   {key}: {value:.3f}")
    print(f"\n   Best Sharpe Ratio: {opt_result.best_sharpe:.3f}")
    
    # 3. Breakeven analysis
    print("\n\n🛡️ BREAKEVEN PROTECTION ANALYSIS")
    print("-" * 40)
    
    breakeven_df = analyze_breakeven_protection(config)
    print(breakeven_df.to_string(index=False))
    
    # 4. Sensitivity analysis on key parameter
    print("\n\n📈 SENSITIVITY: Initial Weight %")
    print("-" * 40)
    
    sensitivity = analyzer.sensitivity_analysis(
        'initial_weight_pct',
        [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    )
    print(sensitivity.to_string(index=False))
    
    return {
        'strategy_comparison': strategy_comparison,
        'optimization': opt_result,
        'breakeven': breakeven_df,
        'sensitivity': sensitivity
    }


if __name__ == "__main__":
    results = run_optimization_suite(n_iterations=50)
