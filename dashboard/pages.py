"""
OptiCloud.ai — Page Layouts (Premium)

Each public function returns a Dash component tree for one dashboard page.
Design language matched to the reference HTML dashboard.
"""

from dash import html, dcc, dash_table


# ── Helpers ────────────────────────────────────────────────────────────────

def _kpi(label, vid, sid=None, icon=None, foot_id=None):
    """Glassmorphism KPI card with icon header, large value, optional footer."""
    head = html.Div(className='kpi-head', children=[
        html.Span(label),
        html.I(className=icon) if icon else html.Span(),
    ])
    ch = [
        head,
        html.Div(id=vid, className='kpi-value', children='—'),
    ]
    if sid:
        ch.append(html.Div(id=sid, className='kpi-foot'))
    if foot_id:
        ch.append(html.Div(id=foot_id))
    return html.Div(className='kpi-card', children=ch)


def _panel(title, children, subtitle=None, right=None):
    """Glassmorphism panel with panel-head pattern."""
    left = [html.H3(title)]
    if subtitle:
        left.append(html.P(subtitle))
    head_children = [html.Div(left)]
    if right:
        head_children.append(right)
    return html.Div(className='panel', children=[
        html.Div(className='panel-head', children=head_children),
        *children,
    ])


def _chart(title, gid, h=280, subtitle=None, right=None):
    """Panel wrapping a dcc.Graph."""
    left = [html.H3(title)]
    if subtitle:
        left.append(html.P(subtitle))
    head_children = [html.Div(left)]
    if right:
        head_children.append(right)
    return html.Div(className='panel', children=[
        html.Div(className='panel-head', children=head_children),
        dcc.Graph(id=gid, config={'displayModeBar': False, 'responsive': True},
                  style={'height': f'{h}px', 'width': '100%'}),
    ])


# ═══════════════════════════════════════════════════════════════════════════
#  Overview
# ═══════════════════════════════════════════════════════════════════════════

def overview(can_execute: bool = True):
    run_btn = html.Button(
        [
            html.I(className='fa-solid fa-play' if can_execute else 'fa-solid fa-lock'),
            'Run AI Pipeline' if can_execute else 'Admin Only (Read-Only)',
        ],
        id='run-pipeline-btn',
        className='primary-btn',
        n_clicks=0,
        disabled=not can_execute,
        style={} if can_execute else {'opacity': '0.5', 'cursor': 'not-allowed'},
    )

    return html.Div(className='page-wrap', children=[
        dcc.Interval(id='ov-tick', interval=30_000, n_intervals=0),

        # ── AI Hero Banner ─────────────────────────────────────────────
        html.Div(className='ai-hero', children=[
            html.Div(className='hero-glow'),
            html.Div(className='ai-orb', children=[
                html.Div(className='orb-core', children=[
                    html.I(className='fa-solid fa-brain'),
                ]),
            ]),
            html.Div(className='hero-copy', children=[
                html.Div(className='eyebrow', children=[
                    html.Span(className='live-dot'),
                    ' AUTONOMOUS MODE ACTIVE',
                ]),
                html.H2('AI Optimization Engine'),
                html.P('Continuously analyzing VM workloads, cost patterns '
                       'and performance metrics for autonomous rightsizing.'),
                html.Div(className='hero-stats', id='hero-stats', children=[
                    html.Div([
                        html.Span('Decisions made'),
                        html.Strong('—', id='hs-dec'),
                    ]),
                    html.Div([
                        html.Span('Deployments'),
                        html.Strong('—', id='hs-dep'),
                    ]),
                    html.Div([
                        html.Span('Est. monthly savings'),
                        html.Strong('—', id='hs-sav'),
                    ]),
                    html.Div([
                        html.Span('Avg CPU (6 h)'),
                        html.Strong('—', id='hs-cpu'),
                    ]),
                ]),
            ]),
            html.Div(className='hero-actions', children=[
                run_btn,
                dcc.Loading(
                    type='dot', color='#2c2a29',
                    children=html.Div(id='pipeline-status', className='pipeline-status'),
                ),
            ]),
        ]),

        # ── KPI Cards ─────────────────────────────────────────────────
        html.Div(className='kpi-grid', children=[
            _kpi('Est. Savings / mo', 'k-sav', 'k-sav-s',
                 icon='fa-solid fa-piggy-bank'),
            _kpi('Decisions', 'k-dec', 'k-dec-s',
                 icon='fa-solid fa-code-branch'),
            _kpi('Deployments', 'k-dep', 'k-dep-s',
                 icon='fa-solid fa-rocket'),
            _kpi('Avg CPU (6 h)', 'k-cpu', foot_id='k-cpu-bar',
                 icon='fa-solid fa-microchip'),
        ]),

        # ── Charts Row ────────────────────────────────────────────────
        html.Div(className='content-grid wide', children=[
            _chart('CPU — Last 24 h', 'ov-cpu',
                   subtitle='Real-time VM processor utilisation'),
            _chart('Decision Breakdown', 'ov-donut',
                   subtitle='Distribution of optimisation actions'),
        ]),

        # ── Latest AI Explanation ─────────────────────────────────────
        html.Div(className='panel', style={'marginTop': '16px'}, children=[
            html.Div(className='panel-head', children=[
                html.Div([
                    html.H3([
                        html.I(className='fa-solid fa-robot accent-icon'),
                        ' Latest AI Explanation',
                    ]),
                    html.P('Human-readable audit narrative generated by ExplainAgent'),
                ]),
                dcc.Link(
                    ['All Explanations ', html.I(className='fa-solid fa-arrow-right')],
                    href='/explanations',
                    className='ghost-link',
                ),
            ]),
            html.Div(id='ov-explain'),
        ]),

        # ── Recent Decisions Table ────────────────────────────────────
        html.Div(className='panel', style={'marginTop': '16px'}, children=[
            html.Div(className='panel-head', children=[
                html.Div([
                    html.H3([
                        html.I(className='fa-solid fa-bolt accent-icon'),
                        ' Recent Decisions',
                    ]),
                    html.P('Latest actions taken by the optimizer'),
                ]),
                dcc.Link(
                    ['Inspect Decisions ', html.I(className='fa-solid fa-arrow-right')],
                    href='/decisions',
                    className='ghost-link',
                ),
            ]),
            html.Div(id='ov-table'),
        ]),
    ])


# ═══════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════

def metrics_page():
    return html.Div(className='page-wrap', children=[
        html.Div(className='section-heading', children=[
            html.Div([
                html.Span('OBSERVABILITY', className='eyebrow'),
                html.H2('Metrics'),
                html.P('VM resource utilisation signals across your infrastructure.'),
            ]),
        ]),

        html.Div(className='filter-bar', children=[
            html.Span('Time range', className='filter-label'),
            dcc.Dropdown(
                id='m-range',
                options=[
                    {'label': '6 hours',  'value': 6},
                    {'label': '24 hours', 'value': 24},
                    {'label': '7 days',   'value': 168},
                    {'label': '30 days',  'value': 720},
                    {'label': 'All',      'value': 0},
                ],
                value=24, clearable=False,
                className='dark-dd', style={'width': '160px'},
            ),
        ]),

        html.Div(className='content-grid', children=[
            _chart('CPU Utilisation', 'm-cpu',
                   subtitle='Processor load percentage'),
            _chart('Available Memory', 'm-mem',
                   subtitle='Free memory in GB'),
        ]),
        html.Div(className='content-grid',
                 style={'marginTop': '16px'}, children=[
            _chart('Disk I/O', 'm-disk',
                   subtitle='Read/write operations per second'),
            _chart('Network Traffic', 'm-net',
                   subtitle='Inbound/outbound throughput in MB'),
        ]),
    ])


# ═══════════════════════════════════════════════════════════════════════════
#  Forecasts
# ═══════════════════════════════════════════════════════════════════════════

def forecasts():
    return html.Div(className='page-wrap', children=[
        html.Div(className='section-heading', children=[
            html.Div([
                html.Span('ANALYTICS', className='eyebrow'),
                html.H2('Forecasts'),
                html.P('Historical trends with rolling average projections.'),
            ]),
        ]),

        html.Div(className='filter-bar', children=[
            html.Span('Metric', className='filter-label'),
            dcc.Dropdown(
                id='f-metric',
                options=[
                    {'label': 'CPU %',          'value': 'cpu_percent'},
                    {'label': 'Memory (GB)',     'value': 'available_memory'},
                    {'label': 'Disk Read Ops',   'value': 'disk_read_ops'},
                    {'label': 'Disk Write Ops',  'value': 'disk_write_ops'},
                    {'label': 'Network In',      'value': 'network_in_bytes'},
                    {'label': 'Network Out',     'value': 'network_out_bytes'},
                ],
                value='cpu_percent', clearable=False,
                className='dark-dd', style={'width': '200px'},
            ),
            html.Span(id='f-badge', className='confidence-badge', children=[
                html.I(className='fa-solid fa-chart-line',
                       style={'marginRight': '5px'}),
                'Prophet ML Forecast',
            ]),
        ]),

        _chart('Trend & Prophet Forecast', 'f-chart', h=360,
               subtitle='Actual metrics, Prophet ML forecast & 95% confidence band'),

        # ── Forecast Stats ────────────────────────────────────────────
        html.Div(className='forecast-stats', style={'marginTop': '16px'},
                 children=[
            html.Div(className='forecast-stat', children=[
                html.Span('Average'),
                html.Strong('—', id='f-avg'),
            ]),
            html.Div(className='forecast-stat', children=[
                html.Span('Minimum'),
                html.Strong('—', id='f-min'),
            ]),
            html.Div(className='forecast-stat', children=[
                html.Span('Maximum'),
                html.Strong('—', id='f-max'),
            ]),
            html.Div(className='forecast-stat', children=[
                html.Span('Std Deviation'),
                html.Strong('—', id='f-std'),
            ]),
        ]),
    ])


# ═══════════════════════════════════════════════════════════════════════════
#  Decisions
# ═══════════════════════════════════════════════════════════════════════════

_COLS = [
    {'name': 'Time',       'id': 'time_fmt'},
    {'name': 'Action',     'id': 'action'},
    {'name': 'From',       'id': 'current_size'},
    {'name': 'To',         'id': 'recommended_size'},
    {'name': 'Confidence', 'id': 'confidence'},
    {'name': 'Risk',       'id': 'risk_level'},
    {'name': 'Savings/mo', 'id': 'savings_fmt'},
    {'name': 'Status',     'id': 'status'},
]

_CELL = dict(
    backgroundColor='transparent', color='#22201e', fontSize='12.5px',
    border='none', borderBottom='1px solid rgba(44,42,41,.08)',
    padding='12px 14px', textAlign='left',
    fontFamily="'DM Sans', system-ui, sans-serif",
)

_HDR = dict(
    backgroundColor='rgba(227,219,212,.75)', color='#59534d',
    fontWeight='600', fontSize='11px', textTransform='uppercase',
    letterSpacing='.06em',
    border='none', borderBottom='1px solid rgba(44,42,41,.16)',
    padding='12px 14px',
    fontFamily="'DM Sans', system-ui, sans-serif",
)

_COND = [
    {'if': {'state': 'selected'},
     'backgroundColor': 'rgba(44,42,41,.07)', 'border': 'none'},
    {'if': {'state': 'active'},
     'backgroundColor': 'rgba(44,42,41,.04)', 'border': 'none'},
    # Action colours
    {'if': {'filter_query': '{action} = "downsize"', 'column_id': 'action'},
     'color': '#109e6b', 'fontWeight': '600'},
    {'if': {'filter_query': '{action} = "upsize"', 'column_id': 'action'},
     'color': '#d97706', 'fontWeight': '600'},
    {'if': {'filter_query': '{action} = "hold"', 'column_id': 'action'},
     'color': '#5c554e', 'fontWeight': '600'},
    # Risk colours
    {'if': {'filter_query': '{risk_level} = "LOW"', 'column_id': 'risk_level'},
     'color': '#109e6b', 'fontWeight': '600'},
    {'if': {'filter_query': '{risk_level} = "MEDIUM"', 'column_id': 'risk_level'},
     'color': '#d97706', 'fontWeight': '600'},
    {'if': {'filter_query': '{risk_level} = "HIGH"', 'column_id': 'risk_level'},
     'color': '#c83e4d', 'fontWeight': '600'},
    # Deployment status colours
    {'if': {'filter_query': '{status} = "completed" || {status} = "dry_run"', 'column_id': 'status'},
     'color': '#109e6b', 'fontWeight': '600'},
    {'if': {'filter_query': '{status} = "skipped"', 'column_id': 'status'},
     'color': '#857d75'},
    {'if': {'filter_query': '{status} = "pending" || {status} = "approved" || {status} = "executing"', 'column_id': 'status'},
     'color': '#2c2a29', 'fontWeight': '600'},
    {'if': {'filter_query': '{status} = "failed" || {status} = "rejected" || {status} = "rolled_back"', 'column_id': 'status'},
     'color': '#c83e4d', 'fontWeight': '600'},
]


def decisions_page():
    return html.Div(className='page-wrap', children=[
        html.Div(className='section-heading', children=[
            html.Div([
                html.Span('AUTOMATION', className='eyebrow'),
                html.H2('Decisions'),
                html.P('Optimisation history and AI explanations.'),
            ]),
        ]),

        html.Div(className='filter-bar', children=[
            html.Span('Filter', className='filter-label'),
            dcc.Dropdown(
                id='d-filter',
                options=[
                    {'label': 'All',      'value': 'all'},
                    {'label': 'Downsize', 'value': 'downsize'},
                    {'label': 'Upsize',   'value': 'upsize'},
                    {'label': 'Hold',     'value': 'hold'},
                ],
                value='all', clearable=False,
                className='dark-dd', style={'width': '140px'},
            ),
        ]),

        # ── Pipeline Visualization ────────────────────────────────────
        html.Div(className='panel', style={'marginBottom': '16px'}, children=[
            html.Div(className='panel-head', children=[
                html.Div([
                    html.H3([
                        html.I(className='fa-solid fa-wand-magic-sparkles accent-icon'),
                        ' Decision Pipeline',
                    ]),
                    html.P('How OptiCloud.ai evaluates opportunities'),
                ]),
            ]),
            html.Div(className='pipeline', children=[
                html.Div(className='pipeline-step', children=[
                    html.Span(className='pipeline-icon', children=[
                        html.I(className='fa-solid fa-magnifying-glass-chart'),
                    ]),
                    html.Div([
                        html.Strong('Detect'),
                        html.Small('Identify anomalies & waste'),
                    ]),
                ]),
                html.Div(className='pipeline-line'),
                html.Div(className='pipeline-step', children=[
                    html.Span(className='pipeline-icon', children=[
                        html.I(className='fa-solid fa-brain'),
                    ]),
                    html.Div([
                        html.Strong('Predict'),
                        html.Small('Model cost / performance impact'),
                    ]),
                ]),
                html.Div(className='pipeline-line'),
                html.Div(className='pipeline-step', children=[
                    html.Span(className='pipeline-icon', children=[
                        html.I(className='fa-solid fa-code-branch'),
                    ]),
                    html.Div([
                        html.Strong('Decide'),
                        html.Small('Rank safe autonomous actions'),
                    ]),
                ]),
                html.Div(className='pipeline-line'),
                html.Div(className='pipeline-step', children=[
                    html.Span(className='pipeline-icon success-bg', children=[
                        html.I(className='fa-solid fa-check'),
                    ]),
                    html.Div([
                        html.Strong('Optimize'),
                        html.Small('Execute approved actions'),
                    ]),
                ]),
            ]),
        ]),

        # ── Decisions Table ───────────────────────────────────────────
        html.Div(className='panel', children=[
            html.Div(className='panel-head', children=[
                html.Div([
                    html.H3('Optimisation Decisions'),
                    html.P('Select any row to inspect its AI explanation (latest auto-selected)'),
                ]),
                dcc.Link(
                    ['Full Explanations Log ', html.I(className='fa-solid fa-arrow-right')],
                    href='/explanations',
                    className='ghost-link',
                ),
            ]),
            dash_table.DataTable(
                id='d-table', columns=_COLS, data=[],
                row_selectable='single', selected_rows=[],
                page_size=10,
                style_table={'overflowX': 'auto'},
                style_header=_HDR, style_cell=_CELL,
                style_data_conditional=_COND,
                style_as_list_view=True,
            ),
        ]),

        # ── AI Explanation Detail ─────────────────────────────────────
        html.Div(
            id='d-detail', className='panel',
            style={'marginTop': '16px', 'display': 'none'},
            children=[
                html.Div(className='panel-head', children=[
                    html.Div([
                        html.H3([
                            html.I(className='fa-solid fa-robot accent-icon'),
                            ' AI Explanation',
                        ]),
                        html.P('Generated reasoning for this decision'),
                    ]),
                    html.Div(id='d-summary'),
                ]),
                html.Div(id='d-reason', style={
                    'fontSize': '13px', 'color': '#59534d',
                    'marginBottom': '12px',
                }),
                dcc.Markdown(id='d-explain', className='explanation-box explanation-md'),
                html.Div(id='d-meta', style={
                    'fontSize': '11.5px', 'color': '#857d75',
                    'marginTop': '12px',
                }),
            ],
        ),
    ])


# ═══════════════════════════════════════════════════════════════════════════
#  Explanations (Observability & LLM Audit Narratives)
# ═══════════════════════════════════════════════════════════════════════════

def explanations_page():
    return html.Div(className='page-wrap', children=[
        dcc.Interval(id='ex-tick', interval=30_000, n_intervals=0),

        html.Div(className='section-heading', children=[
            html.Div([
                html.Span('OBSERVABILITY & AUDIT', className='eyebrow'),
                html.H2('AI Explanations'),
                html.P('LLM-generated narratives, decision reasoning, forecast context, and token telemetry.'),
            ]),
        ]),

        # ── LLM Observability KPI Cards ───────────────────────────────
        html.Div(className='kpi-grid', children=[
            _kpi('Explanations Logged', 'ex-total', 'ex-total-s',
                 icon='fa-solid fa-comment-dots'),
            _kpi('Active LLM Model', 'ex-model', 'ex-model-s',
                 icon='fa-solid fa-robot'),
            _kpi('Total Tokens', 'ex-tokens', 'ex-tokens-s',
                 icon='fa-solid fa-microchip'),
            _kpi('Total LLM Cost', 'ex-cost', 'ex-cost-s',
                 icon='fa-solid fa-coins'),
        ]),

        # ── Filter Bar ────────────────────────────────────────────────
        html.Div(className='filter-bar', children=[
            html.Span('Action', className='filter-label'),
            dcc.Dropdown(
                id='ex-action-filter',
                options=[
                    {'label': 'All Actions', 'value': 'all'},
                    {'label': 'Downsize',    'value': 'downsize'},
                    {'label': 'Upsize',      'value': 'upsize'},
                    {'label': 'Hold',        'value': 'hold'},
                ],
                value='all', clearable=False,
                className='dark-dd', style={'width': '155px'},
            ),
            html.Span('Mode', className='filter-label'),
            dcc.Dropdown(
                id='ex-mode-filter',
                options=[
                    {'label': 'All Modes', 'value': 'all'},
                    {'label': 'Live LLM',  'value': 'live'},
                    {'label': 'Offline',   'value': 'offline'},
                    {'label': 'Error',     'value': 'error'},
                ],
                value='all', clearable=False,
                className='dark-dd', style={'width': '145px'},
            ),
        ]),

        # ── Explanation Cards Feed ────────────────────────────────────
        html.Div(id='ex-feed'),
    ])
