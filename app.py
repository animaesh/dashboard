import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import mrm_metrics

# Load Data
data_path = "credit_card_data.csv"
try:
    df = pd.read_csv(data_path)
    df['report_date'] = pd.to_datetime(df['report_date'])
except FileNotFoundError:
    # Ensure this runs even if data generation was skipped in a fresh session (though satisfied here)
    print("Data file not found, please run generate_data.py first.")
    df = pd.DataFrame()

# Initialize App
app = dash.Dash(__name__, external_stylesheets=['https://codepen.io/chriddyp/pen/bWLwgP.css'])
app.title = "MRM Dashboard"

# --- Layout Helpers ---
def create_card(title, content):
    return html.Div([
        html.H4(title, style={'textAlign': 'center', 'color': '#2c3e50'}),
        content
    ], style={'border': '1px solid #ddd', 'borderRadius': '5px', 'padding': '20px', 'margin': '10px', 'boxShadow': '2px 2px 5px rgba(0,0,0,0.1)'})

# --- Layout ---
app.layout = html.Div([
    html.H1("Model Risk Management Dashboard: Credit Card Lending", style={'textAlign': 'center', 'marginBottom': '30px'}),
    
    html.Div([
        html.Label("Select Date Range:"),
        dcc.DatePickerRange(
            id='date-picker-range',
            start_date=df['report_date'].min(),
            end_date=df['report_date'].max(),
            display_format='YYYY-MM-DD'
        ),
    ], style={'textAlign': 'center', 'marginBottom': '20px'}),

    dcc.Tabs([
        dcc.Tab(label='Stability (PSI)', children=[
            html.Div([
                html.H3("Population Stability Index (PSI)", style={'textAlign': 'center'}),
                html.Div([
                     dcc.Dropdown(
                        id='psi-feature-dropdown',
                        options=[{'label': c, 'value': c} for c in ['model_score', 'bureau_score', 'annual_income', 'dti', 'utilization', 'recent_inquiries']],
                        value='model_score',
                        style={'width': '50%', 'margin': 'auto'}
                    )
                ], style={'padding': '20px'}),
                dcc.Graph(id='psi-trend-graph')
            ])
        ]),
        
        dcc.Tab(label='Performance (AUC)', children=[
            html.Div([
                html.H3("Model Performance (AUC-ROC)", style={'textAlign': 'center'}),
                dcc.Graph(id='auc-trend-graph'),
                html.Hr(),
                html.Div([
                    html.Label("Select Month for ROC Curve:"),
                    dcc.Dropdown(
                        id='roc-month-dropdown',
                        options=[{'label': str(d.date()), 'value': str(d)} for d in sorted(df['report_date'].unique())],
                        value=str(df['report_date'].max()),
                        style={'width': '50%', 'margin': 'auto'}
                    ),
                    dcc.Graph(id='roc-curve-graph')
                ])
            ])
        ]),
        
        dcc.Tab(label='Calibration', children=[
            html.Div([
                html.H3("Model Calibration", style={'textAlign': 'center'}),
                html.Div([
                    html.Label("Select Month:"),
                    dcc.Dropdown(
                        id='calibration-month-dropdown',
                        options=[{'label': str(d.date()), 'value': str(d)} for d in sorted(df['report_date'].unique())],
                        value=str(df['report_date'].max()),
                        style={'width': '50%', 'margin': 'auto'}
                    )
                ]),
                html.Div([
                    dcc.Graph(id='calibration-plot', style={'display': 'inline-block', 'width': '50%'}),
                    dcc.Graph(id='obs-vs-exp-bar', style={'display': 'inline-block', 'width': '50%'})
                ])
            ])
        ]),
    ])
], style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1200px', 'margin': 'auto'})

# --- Callbacks ---

@callback(
    Output('psi-trend-graph', 'figure'),
    [Input('psi-feature-dropdown', 'value'),
     Input('date-picker-range', 'start_date'),
     Input('date-picker-range', 'end_date')]
)
def update_psi_graph(feature, start_date, end_date):
    filtered_df = df[(df['report_date'] >= start_date) & (df['report_date'] <= end_date)]
    if filtered_df.empty:
        return px.line(title="No Data")

    # Calculate PSI for each month relative to the FIRST month in the selection (Baseline)
    baseline_data = filtered_df[filtered_df['report_date'] == filtered_df['report_date'].min()][feature]
    
    psi_results = []
    dates = sorted(filtered_df['report_date'].unique())
    
    for d in dates:
        current_data = filtered_df[filtered_df['report_date'] == d][feature]
        psi = mrm_metrics.calculate_psi(baseline_data, current_data, buckets=10, bucket_type='quantiles')
        psi_results.append({'Date': d, 'PSI': psi})
        
    psi_df = pd.DataFrame(psi_results)
    
    fig = px.line(psi_df, x='Date', y='PSI', title=f'{feature} PSI (Baseline: {str(pd.to_datetime(start_date).date())})', markers=True)
    fig.add_hline(y=0.1, line_dash="dash", line_color="orange", annotation_text="Warning (0.1)")
    fig.add_hline(y=0.25, line_dash="dash", line_color="red", annotation_text="Critical (0.25)")
    return fig

@callback(
    Output('auc-trend-graph', 'figure'),
    [Input('date-picker-range', 'start_date'),
     Input('date-picker-range', 'end_date')]
)
def update_auc_trend(start_date, end_date):
    filtered_df = df[(df['report_date'] >= start_date) & (df['report_date'] <= end_date)]
    
    auc_results = []
    for d in sorted(filtered_df['report_date'].unique()):
        month_data = filtered_df[filtered_df['report_date'] == d]
        auc = mrm_metrics.calculate_auc(month_data['default_flag'], month_data['model_score'])
        auc_results.append({'Date': d, 'AUC': auc})
        
    auc_df = pd.DataFrame(auc_results)
    fig = px.line(auc_df, x='Date', y='AUC', title='AUC Trend Over Time', markers=True)
    fig.update_yaxes(range=[0.5, 1.0])
    return fig

@callback(
    Output('roc-curve-graph', 'figure'),
    Input('roc-month-dropdown', 'value')
)
def update_roc_curve(selected_date):
    month_data = df[df['report_date'] == selected_date]
    if month_data.empty:
        return {}
    
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(month_data['default_flag'], month_data['model_score'])
    
    fig = px.area(x=fpr, y=tpr, title=f'ROC Curve ({str(pd.to_datetime(selected_date).date())})', labels=dict(x='False Positive Rate', y='True Positive Rate'))
    fig.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
    return fig

@callback(
    [Output('calibration-plot', 'figure'),
     Output('obs-vs-exp-bar', 'figure')],
    Input('calibration-month-dropdown', 'value')
)
def update_calibration(selected_date):
    month_data = df[df['report_date'] == selected_date]
    if month_data.empty:
        return {}, {}
        
    cal_df = mrm_metrics.calculate_calibration(month_data['default_flag'], month_data['model_score'])
    
    # Reliability Diagram
    fig_rel = px.scatter(cal_df, x='avg_score', y='obs_rate', size='count', 
                         title='Reliability Diagram (Predicted vs Actual)',
                         labels={'avg_score': 'Average Predicted Prob', 'obs_rate': 'Observed Default Rate'})
    fig_rel.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
    fig_rel.update_xaxes(range=[0, 1])
    fig_rel.update_yaxes(range=[0, 1])

    # Obs vs Exp Bar
    # Melt for grouped bar chart
    cal_melt = cal_df.melt(id_vars=['bin'], value_vars=['avg_score', 'obs_rate'], var_name='Metric', value_name='Rate')
    fig_bar = px.bar(cal_melt, x='bin', y='Rate', color='Metric', barmode='group', title='Observed vs Expected by Bin')
    
    return fig_rel, fig_bar

if __name__ == '__main__':
    app.run(debug=True)
