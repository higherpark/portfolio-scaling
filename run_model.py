#!/usr/bin/env python3
"""
Integrated Scaling Model - Main Runner
======================================

Entry point for running the integrated position scaling and 
risk management backtest.

Usage:
    python run_model.py                    # Run with defaults
    python run_model.py --mode backtest    # Run backtest only
    python run_model.py --mode optimize    # Run optimization
    python run_model.py --mode export      # Full analysis + Excel
    python run_model.py --mode compare     # Strategy comparison
"""

import argparse
import sys
from datetime import datetime

from integrated_position_manager import (
    BacktestConfig, BacktestEngine, BacktestResult,
    SyntheticDataGenerator, run_full_backtest
)
from optimization_framework import (
    ScalingOptimizer, ScenarioAnalyzer, ParameterBounds,
    analyze_breakeven_protection, run_optimization_suite
)
from excel_export import export_full_analysis


def print_header():
    print()
    print("=" * 70)
    print("   INTEGRATED POSITION SCALING & RISK MANAGEMENT MODEL")
    print("=" * 70)
    print()
    print("   Hypothesis:")
    print("   • Enter at 30% of target (20bps floor)")
    print("   • Scale to 65% after 15% of expected return achieved")
    print("   • Scale to 100% after 30% of expected return achieved")
    print("   • Reduce when remaining expected return < 10%")
    print("   • Integrate with volatility-based stop-loss cutting")
    print()
    print("=" * 70)


def mode_backtest(args):
    """Run a single backtest with default parameters"""
    print("\n🚀 RUNNING BACKTEST")
    print("-" * 40)
    
    result = run_full_backtest(seed=args.seed)
    return result


def mode_optimize(args):
    """Run parameter optimization"""
    print("\n🔧 RUNNING OPTIMIZATION")
    print("-" * 40)
    
    config = BacktestConfig()
    optimizer = ScalingOptimizer(config, seed=args.seed)
    bounds = ParameterBounds()
    
    opt_result = optimizer.random_search(
        bounds, 
        n_iterations=args.iterations,
        verbose=True
    )
    
    print("\n" + "=" * 50)
    print("OPTIMAL PARAMETERS FOUND")
    print("=" * 50)
    
    for key, value in opt_result.best_params.items():
        print(f"   {key:25s}: {value:.4f}")
    
    print(f"\n   Best Sharpe Ratio: {opt_result.best_sharpe:.3f}")
    
    if opt_result.best_result:
        print(f"   Total Return:      {opt_result.best_result.total_return:.2%}")
        print(f"   Max Drawdown:      {opt_result.best_result.max_drawdown:.2%}")
    
    return opt_result


def mode_compare(args):
    """Run strategy comparison"""
    print("\n📊 STRATEGY COMPARISON")
    print("-" * 40)
    
    config = BacktestConfig()
    analyzer = ScenarioAnalyzer(config, seed=args.seed)
    
    comparison_df = analyzer.compare_strategies()
    
    print("\n" + comparison_df.to_string(index=False))
    
    return comparison_df


def mode_export(args):
    """Run full analysis and export to Excel"""
    print("\n📝 FULL ANALYSIS & EXCEL EXPORT")
    print("-" * 40)
    
    output_path = export_full_analysis(
        output_path=args.output,
        n_opt_iterations=args.iterations
    )
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Integrated Position Scaling & Risk Management Model'
    )
    parser.add_argument(
        '--mode', '-m',
        choices=['backtest', 'optimize', 'compare', 'export', 'full'],
        default='full',
        help='Execution mode'
    )
    parser.add_argument(
        '--iterations', '-n',
        type=int,
        default=50,
        help='Number of optimization iterations'
    )
    parser.add_argument(
        '--output', '-o',
        default='scaling_model_analysis.xlsx',
        help='Output Excel file path'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    print_header()
    
    if args.mode == 'backtest':
        mode_backtest(args)
    elif args.mode == 'optimize':
        mode_optimize(args)
    elif args.mode == 'compare':
        mode_compare(args)
    elif args.mode == 'export':
        mode_export(args)
    elif args.mode == 'full':
        # Run everything
        print("\n🏃 RUNNING FULL ANALYSIS SUITE")
        print("=" * 40)
        
        # 1. Base backtest
        print("\n[1/4] Running base backtest...")
        result = mode_backtest(args)
        
        # 2. Strategy comparison
        print("\n[2/4] Running strategy comparison...")
        comparison = mode_compare(args)
        
        # 3. Optimization
        print("\n[3/4] Running optimization...")
        opt_result = mode_optimize(args)
        
        # 4. Export
        print("\n[4/4] Exporting to Excel...")
        mode_export(args)
    
    print("\n✅ Complete!")


if __name__ == "__main__":
    main()
