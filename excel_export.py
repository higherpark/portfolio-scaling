"""
Excel Export for Integrated Scaling Model Results
==================================================

Creates a comprehensive Excel workbook with:
1. Dashboard summary
2. Scaling parameters
3. Position lifecycle details
4. Event log (scaling + stop-loss)
5. Strategy comparison
6. Optimization results
7. Breakeven analysis

Author: Quantitative Research
"""

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import LineChart, Reference, BarChart
from openpyxl.utils.dataframe import dataframe_to_rows
from typing import Dict, List, Optional
from datetime import datetime

from integrated_position_manager import (
    BacktestConfig, BacktestEngine, BacktestResult,
    SyntheticDataGenerator, Region, ScalingState
)
from optimization_framework import (
    ScalingOptimizer, ScenarioAnalyzer, ParameterBounds,
    analyze_breakeven_protection, run_optimization_suite
)


# =============================================================================
# STYLE DEFINITIONS
# =============================================================================

# Colors
HEADER_FILL = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
HEADER_FONT = Font(color='FFFFFF', bold=True, size=11)
INPUT_FILL = PatternFill(start_color='BDD7EE', end_color='BDD7EE', fill_type='solid')
INPUT_FONT = Font(color='0000FF', bold=False)
POSITIVE_FILL = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
NEGATIVE_FILL = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
SECTION_FILL = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')

THIN_BORDER = Border(
    left=Side(style='thin'),
    right=Side(style='thin'),
    top=Side(style='thin'),
    bottom=Side(style='thin')
)


def style_header_row(ws, row, start_col=1, end_col=None):
    """Style a header row"""
    if end_col is None:
        end_col = ws.max_column
    for col in range(start_col, end_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = THIN_BORDER


def style_data_cell(ws, row, col, value_type='text'):
    """Style a data cell based on type"""
    cell = ws.cell(row=row, column=col)
    cell.border = THIN_BORDER
    
    if value_type == 'input':
        cell.fill = INPUT_FILL
        cell.font = INPUT_FONT
    elif value_type == 'positive':
        cell.fill = POSITIVE_FILL
    elif value_type == 'negative':
        cell.fill = NEGATIVE_FILL


def auto_column_width(ws, min_width=10, max_width=50):
    """Auto-adjust column widths"""
    from openpyxl.utils import get_column_letter
    for col_idx in range(1, ws.max_column + 1):
        max_length = 0
        column_letter = get_column_letter(col_idx)
        for row_idx in range(1, ws.max_row + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            try:
                if cell.value and len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        adjusted_width = min(max(max_length + 2, min_width), max_width)
        ws.column_dimensions[column_letter].width = adjusted_width


# =============================================================================
# SHEET CREATORS
# =============================================================================

def create_dashboard(wb: Workbook, result: BacktestResult, config: BacktestConfig):
    """Create dashboard summary sheet"""
    
    ws = wb.active
    ws.title = "Dashboard"
    
    # Title
    ws['A1'] = "INTEGRATED POSITION SCALING MODEL"
    ws['A1'].font = Font(size=16, bold=True)
    ws.merge_cells('A1:E1')
    
    ws['A2'] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws['A2'].font = Font(italic=True, color='666666')
    
    # Performance Metrics Section
    ws['A4'] = "PERFORMANCE METRICS"
    ws['A4'].font = Font(bold=True, size=12)
    ws['A4'].fill = SECTION_FILL
    ws.merge_cells('A4:C4')
    
    metrics = [
        ('Total Return', f"{result.total_return:.2%}"),
        ('Annualized Return', f"{result.annualized_return:.2%}"),
        ('Volatility', f"{result.volatility:.2%}"),
        ('Sharpe Ratio', f"{result.sharpe_ratio:.2f}"),
        ('Max Drawdown', f"{result.max_drawdown:.2%}"),
    ]
    
    for i, (label, value) in enumerate(metrics):
        ws.cell(row=5+i, column=1, value=label)
        cell = ws.cell(row=5+i, column=2, value=value)
        if 'Return' in label or 'Drawdown' in label:
            if float(value.strip('%')) >= 0:
                cell.fill = POSITIVE_FILL
            else:
                cell.fill = NEGATIVE_FILL
    
    # Scaling Metrics Section
    ws['A11'] = "SCALING METRICS"
    ws['A11'].font = Font(bold=True, size=12)
    ws['A11'].fill = SECTION_FILL
    ws.merge_cells('A11:C11')
    
    scaling_metrics = [
        ('% Reached Full Weight', f"{result.pct_reached_full_weight:.1%}"),
        ('Profit-Takes Executed', result.profit_takes_executed),
        ('Total Positions', result.total_positions),
    ]
    
    for i, (label, value) in enumerate(scaling_metrics):
        ws.cell(row=12+i, column=1, value=label)
        ws.cell(row=12+i, column=2, value=value)
    
    # Risk Management Section
    ws['A16'] = "RISK MANAGEMENT"
    ws['A16'].font = Font(bold=True, size=12)
    ws['A16'].fill = SECTION_FILL
    ws.merge_cells('A16:C16')
    
    risk_metrics = [
        ('Total Stop-Loss Cuts', result.total_stop_loss_cuts),
        ('Positions Stopped Out', result.positions_stopped_out),
        ('Avg Loss at Stop-Out', f"{result.avg_loss_at_stopout:.2%}"),
        ('Stop-Out Rate', f"{result.positions_stopped_out/result.total_positions:.1%}"),
    ]
    
    for i, (label, value) in enumerate(risk_metrics):
        ws.cell(row=17+i, column=1, value=label)
        ws.cell(row=17+i, column=2, value=value)
    
    # Scaling Parameters Summary
    ws['E4'] = "SCALING PARAMETERS"
    ws['E4'].font = Font(bold=True, size=12)
    ws['E4'].fill = SECTION_FILL
    ws.merge_cells('E4:G4')
    
    params = config.scaling_params
    param_list = [
        ('Initial Weight %', f"{params.initial_weight_pct:.0%}"),
        ('Min Weight (bps)', params.min_weight_bps),
        ('Scale-Up 1 Trigger', f"{params.scale_1_return_pct:.0%} of expected"),
        ('Scale-Up 2 Trigger', f"{params.scale_2_return_pct:.0%} of expected"),
        ('Profit-Take 1', f"<{params.profit_take_1_threshold:.0%} remaining"),
        ('Profit-Take 2', f"<{params.profit_take_2_threshold:.0%} remaining"),
    ]
    
    for i, (label, value) in enumerate(param_list):
        ws.cell(row=5+i, column=5, value=label)
        cell = ws.cell(row=5+i, column=6, value=value)
        cell.fill = INPUT_FILL
        cell.font = INPUT_FONT
    
    auto_column_width(ws)


def create_position_detail(wb: Workbook, result: BacktestResult):
    """Create position detail sheet"""
    
    ws = wb.create_sheet("Position Details")
    
    # Header
    ws['A1'] = "POSITION LIFECYCLE DETAILS"
    ws['A1'].font = Font(size=14, bold=True)
    
    # Add dataframe
    df = result.position_summary
    
    headers = list(df.columns)
    for col, header in enumerate(headers, 1):
        ws.cell(row=3, column=col, value=header)
    style_header_row(ws, 3, 1, len(headers))
    
    for row_idx, row in enumerate(df.itertuples(index=False), 4):
        for col_idx, value in enumerate(row, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            
            # Color code returns
            if headers[col_idx-1] == 'unrealized_return':
                if value and value >= 0:
                    cell.fill = POSITIVE_FILL
                elif value and value < 0:
                    cell.fill = NEGATIVE_FILL
                cell.number_format = '0.00%'
    
    auto_column_width(ws)


def create_event_log(wb: Workbook, result: BacktestResult):
    """Create event log sheet"""
    
    ws = wb.create_sheet("Event Log")
    
    ws['A1'] = "SCALING & STOP-LOSS EVENTS"
    ws['A1'].font = Font(size=14, bold=True)
    
    # Convert event log to DataFrame
    events = result.event_log
    if not events:
        ws['A3'] = "No events recorded"
        return
    
    df = pd.DataFrame(events)
    
    headers = list(df.columns)
    for col, header in enumerate(headers, 1):
        ws.cell(row=3, column=col, value=header)
    style_header_row(ws, 3, 1, len(headers))
    
    for row_idx, row in enumerate(df.itertuples(index=False), 4):
        for col_idx, value in enumerate(row, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            
            # Color code event types
            if headers[col_idx-1] == 'event_type':
                if value == 'SCALE_UP':
                    cell.fill = POSITIVE_FILL
                elif value == 'PROFIT_TAKE':
                    cell.fill = PatternFill(start_color='FFEB9C', end_color='FFEB9C', fill_type='solid')
                elif value == 'STOP_LOSS_CUT':
                    cell.fill = NEGATIVE_FILL
    
    auto_column_width(ws)


def create_strategy_comparison(wb: Workbook, comparison_df: pd.DataFrame):
    """Create strategy comparison sheet"""
    
    ws = wb.create_sheet("Strategy Comparison")
    
    ws['A1'] = "SCALING STRATEGY COMPARISON"
    ws['A1'].font = Font(size=14, bold=True)
    
    ws['A2'] = "Comparison of different entry/scaling approaches"
    ws['A2'].font = Font(italic=True, color='666666')
    
    headers = list(comparison_df.columns)
    for col, header in enumerate(headers, 1):
        ws.cell(row=4, column=col, value=header)
    style_header_row(ws, 4, 1, len(headers))
    
    for row_idx, row in enumerate(comparison_df.itertuples(index=False), 5):
        for col_idx, value in enumerate(row, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            
            if isinstance(value, float):
                if headers[col_idx-1] in ['Total Return', 'Ann. Return', 'Max DD', '% Full Weight']:
                    cell.value = value
                    cell.number_format = '0.00%'
                else:
                    cell.value = round(value, 3)
            else:
                cell.value = value
            
            # Highlight best Sharpe
            if headers[col_idx-1] == 'Sharpe':
                if value == comparison_df['Sharpe'].max():
                    cell.fill = POSITIVE_FILL
                    cell.font = Font(bold=True)
    
    # Add bar chart for Sharpe comparison
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "Sharpe Ratio by Strategy"
    chart.y_axis.title = "Sharpe Ratio"
    
    data = Reference(ws, min_col=5, min_row=4, max_row=4+len(comparison_df), max_col=5)
    cats = Reference(ws, min_col=1, min_row=5, max_row=4+len(comparison_df))
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.shape = 4
    
    ws.add_chart(chart, "J4")
    
    auto_column_width(ws)


def create_breakeven_analysis(wb: Workbook, breakeven_df: pd.DataFrame):
    """Create breakeven protection analysis sheet"""
    
    ws = wb.create_sheet("Breakeven Analysis")
    
    ws['A1'] = "BREAKEVEN PROTECTION ANALYSIS"
    ws['A1'].font = Font(size=14, bold=True)
    
    ws['A2'] = "How the integrated system protects capital at each cut level"
    ws['A2'].font = Font(italic=True, color='666666')
    
    headers = list(breakeven_df.columns)
    for col, header in enumerate(headers, 1):
        ws.cell(row=4, column=col, value=header)
    style_header_row(ws, 4, 1, len(headers))
    
    for row_idx, row in enumerate(breakeven_df.itertuples(index=False), 5):
        for col_idx, value in enumerate(row, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            
            if isinstance(value, float):
                cell.value = round(value, 2)
            else:
                cell.value = value
    
    # Add explanation
    row = 5 + len(breakeven_df) + 2
    ws.cell(row=row, column=1, value="KEY INSIGHT:")
    ws.cell(row=row, column=1).font = Font(bold=True)
    
    ws.cell(row=row+1, column=1, value="By starting at reduced weight (30% of target), the maximum portfolio impact")
    ws.cell(row=row+2, column=1, value="from a full stop-out is significantly reduced vs. entering at full weight.")
    ws.cell(row=row+3, column=1, value="")
    ws.cell(row=row+4, column=1, value="The scaling rules ensure we only increase exposure after the thesis confirms,")
    ws.cell(row=row+5, column=1, value="meaning stop-outs primarily occur at the smaller initial weight.")
    
    auto_column_width(ws)


def create_optimization_results(wb: Workbook, opt_result):
    """Create optimization results sheet"""
    
    ws = wb.create_sheet("Optimization")
    
    ws['A1'] = "PARAMETER OPTIMIZATION RESULTS"
    ws['A1'].font = Font(size=14, bold=True)
    
    # Best parameters
    ws['A3'] = "OPTIMAL PARAMETERS"
    ws['A3'].font = Font(bold=True, size=12)
    ws['A3'].fill = SECTION_FILL
    ws.merge_cells('A3:C3')
    
    row = 4
    for param, value in opt_result.best_params.items():
        ws.cell(row=row, column=1, value=param)
        cell = ws.cell(row=row, column=2, value=round(value, 4))
        cell.fill = INPUT_FILL
        cell.font = INPUT_FONT
        row += 1
    
    ws.cell(row=row+1, column=1, value="Best Sharpe Ratio")
    ws.cell(row=row+1, column=1).font = Font(bold=True)
    ws.cell(row=row+1, column=2, value=round(opt_result.best_sharpe, 3))
    ws.cell(row=row+1, column=2).fill = POSITIVE_FILL
    
    # Convergence chart
    if opt_result.convergence_history:
        ws['E3'] = "CONVERGENCE"
        ws['E3'].font = Font(bold=True)
        
        for i, sharpe in enumerate(opt_result.convergence_history[:50]):  # First 50
            ws.cell(row=4+i, column=5, value=i+1)
            ws.cell(row=4+i, column=6, value=round(sharpe, 4))
        
        chart = LineChart()
        chart.title = "Optimization Convergence"
        chart.y_axis.title = "Best Sharpe"
        chart.x_axis.title = "Iteration"
        
        data = Reference(ws, min_col=6, min_row=3, max_row=3+min(50, len(opt_result.convergence_history)))
        chart.add_data(data, titles_from_data=True)
        
        ws.add_chart(chart, "H3")
    
    auto_column_width(ws)


def create_regional_stoploss(wb: Workbook, config: BacktestConfig):
    """Create regional stop-loss parameters sheet"""
    
    ws = wb.create_sheet("Regional Stop-Loss")
    
    ws['A1'] = "REGIONAL STOP-LOSS PARAMETERS"
    ws['A1'].font = Font(size=14, bold=True)
    
    ws['A2'] = "Volatility-adjusted cut levels by region (in σ units)"
    ws['A2'].font = Font(italic=True, color='666666')
    
    headers = ['Region', 'Cut 1 (σ)', 'Cut 2 (σ)', 'Cut 3 (σ)', 'Philosophy']
    for col, header in enumerate(headers, 1):
        ws.cell(row=4, column=col, value=header)
    style_header_row(ws, 4, 1, len(headers))
    
    philosophies = {
        'US': 'Tight initial discipline, measured progression',
        'EUROPE': 'Balanced approach',
        'ASIA': 'Wider initial tolerance (high vol), accelerated cuts',
        'EMERGING': 'Most tolerant initial, aggressive exit'
    }
    
    row = 5
    for region, params in config.region_stop_loss.items():
        ws.cell(row=row, column=1, value=region.value)
        for i, level in enumerate(params.cut_levels):
            cell = ws.cell(row=row, column=2+i, value=level)
            cell.fill = INPUT_FILL
            cell.font = INPUT_FONT
        ws.cell(row=row, column=5, value=philosophies.get(region.value, ''))
        row += 1
    
    # Example calculation
    row += 2
    ws.cell(row=row, column=1, value="EXAMPLE CALCULATION")
    ws.cell(row=row, column=1).font = Font(bold=True)
    
    ws.cell(row=row+1, column=1, value="Stock: $100 entry, 1.5% daily vol (24% annual)")
    ws.cell(row=row+2, column=1, value="US Region: Cut 1 at 1.2σ = 1.2 × 1.5% = 1.8% loss = $98.20")
    ws.cell(row=row+3, column=1, value="Asia Region: Cut 1 at 2.0σ = 2.0 × 1.5% = 3.0% loss = $97.00")
    
    auto_column_width(ws)


# =============================================================================
# MAIN EXPORT FUNCTION
# =============================================================================

def export_full_analysis(output_path: str = 'scaling_model_analysis.xlsx',
                         n_opt_iterations: int = 50) -> str:
    """
    Run full analysis and export to Excel.
    
    Args:
        output_path: Path for output Excel file
        n_opt_iterations: Number of optimization iterations
    
    Returns:
        Path to created file
    """
    
    print("=" * 60)
    print("EXPORTING INTEGRATED SCALING MODEL ANALYSIS")
    print("=" * 60)
    
    # Run base backtest
    print("\n📊 Running base backtest...")
    config = BacktestConfig()
    generator = SyntheticDataGenerator(seed=42)
    prices, regions = generator.generate_prices(300, config.start_date, config.end_date)
    entries = generator.generate_position_entries(
        list(prices.columns), regions, prices, config.num_holdings
    )
    
    engine = BacktestEngine(config)
    result = engine.run(prices, entries)
    
    # Run strategy comparison
    print("📈 Running strategy comparison...")
    analyzer = ScenarioAnalyzer(config, seed=42)
    comparison_df = analyzer.compare_strategies()
    
    # Run optimization
    print(f"🔧 Running optimization ({n_opt_iterations} iterations)...")
    optimizer = ScalingOptimizer(config, seed=42)
    bounds = ParameterBounds()
    opt_result = optimizer.random_search(bounds, n_iterations=n_opt_iterations, verbose=False)
    
    # Breakeven analysis
    print("🛡️ Running breakeven analysis...")
    breakeven_df = analyze_breakeven_protection(config)
    
    # Create workbook
    print("\n📝 Creating Excel workbook...")
    wb = Workbook()
    
    create_dashboard(wb, result, config)
    create_position_detail(wb, result)
    create_event_log(wb, result)
    create_strategy_comparison(wb, comparison_df)
    create_breakeven_analysis(wb, breakeven_df)
    create_optimization_results(wb, opt_result)
    create_regional_stoploss(wb, config)
    
    # Save
    wb.save(output_path)
    print(f"\n✅ Saved to: {output_path}")
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', '-o', default='scaling_model_analysis.xlsx')
    parser.add_argument('--iterations', '-n', type=int, default=50)
    args = parser.parse_args()
    
    export_full_analysis(args.output, args.iterations)
