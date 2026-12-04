"""
OptiCloud.ai — Dashboard (Premium + Full Agent Pipeline Integration)
────────────────────────────────────────────────────────────────────
Run :  python app.py           (from the dashboard/ folder)
       python dashboard/app.py (from the project root)
Open:  http://localhost:8050
Deps:  pip install dash pandas
"""

import logging
import secrets
import sys
import os

_DASH_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_DASH_DIR, '..'))
for _p in (_DASH_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dash
from dash import html, dcc, Input, Output, State
from flask import has_request_context, session as flask_session
import plotly.graph_objects as go
import pandas as pd

import db
import pages
from Agents.audit_logger import AuditLogger
from Agents.auth_guard import UserRole, authenticate_user
from Agents.state_machines import ForecastChartMode, PipelineStage

logger = logging.getLogger("opticloud_dashboard")

try:
    from config.app import LocalMonitor, run_pipeline
    from Agents.agent_forecast import ForecastAgent
    _PIPELINE_AVAILABLE = True
except Exception:
    _PIPELINE_AVAILABLE = False
    LocalMonitor = None
    run_pipeline = None
    ForecastAgent = None


# ═══════════════════════════════════════════════════════════════════════════
#  App — with Inter font + Font Awesome CDN
# ═══════════════════════════════════════════════════════════════════════════

external_stylesheets = [
    'https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap',
    'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css',
]

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    title='OptiCloud.ai',
    update_title=None,
    external_stylesheets=external_stylesheets,
)

server = app.server  # for production WSGI deployment
server.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
server.config["SESSION_COOKIE_HTTPONLY"] = True
server.config["SESSION_COOKIE_SAMESITE"] = "Lax"
if os.getenv("OPTICLOUD_SECURE_COOKIES", "").lower() == "true":
    server.config["SESSION_COOKIE_SECURE"] = True


def _resolve_authenticated_user(client_session: dict | None) -> dict | None:
    """Return the verified user dict.

    Inside an HTTP request context, read from the server-signed Flask session
    cookie so client-side ``sessionStorage`` tampering cannot escalate roles.
    Outside a request context (direct unit-test calls), fall back to
    ``client_session``.
    """
    if has_request_context():
        user = flask_session.get("user")
        return user if isinstance(user, dict) and user.get("username") else None
    return (
        client_session
        if isinstance(client_session, dict) and client_session.get("username")
        else None
    )


# ── Chart defaults — matched to reference design ──────────────────────────

_L = dict(
    autosize=True,
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(
        color='#59534d', size=11,
        family="'DM Sans', system-ui, -apple-system, sans-serif",
    ),
    margin=dict(l=46, r=14, t=28, b=36),
    xaxis=dict(gridcolor='rgba(44,42,41,.08)',
               linecolor='rgba(44,42,41,.18)', zeroline=False,
               tickfont=dict(color='#857d75', size=11)),
    yaxis=dict(gridcolor='rgba(44,42,41,.08)',
               linecolor='rgba(44,42,41,.18)', zeroline=False,
               tickfont=dict(color='#857d75', size=11)),
    hoverlabel=dict(bgcolor='#faf8f5', bordercolor='rgba(44,42,41,.24)',
                    font_color='#22201e', font_size=12,
                    font_family='DM Sans, sans-serif'),
    legend=dict(font_size=11, bgcolor='rgba(0,0,0,0)',
                font_color='#59534d'),
)

# Colour palette matched to the warm stone & charcoal editorial theme
CYA, GRN, PUR, ORG, RED, BLU = (
    '#2c2a29', '#109e6b', '#5c554e', '#d97706', '#c83e4d', '#8a8178'
)


def _fig(**kw):
    """Blank figure with the OptiCloud warm editorial theme."""
    return go.Figure(layout={**_L, **kw})


def _empty_fig(msg='No data available'):
    """Figure showing a centred placeholder message."""
    fig = _fig()
    fig.add_annotation(
        text=msg, xref='paper', yref='paper', x=.5, y=.5,
        showarrow=False, font=dict(color='#857d75', size=14),
    )
    return fig


def _area(fig, df, col, color=CYA, name=None):
    """Add a smooth area trace to *fig*."""
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    fig.add_trace(go.Scatter(
        x=df['timestamp'], y=df[col], name=name or col,
        mode='lines', line=dict(color=color, width=2, shape='spline'),
        fill='tozeroy', fillcolor=f'rgba({r},{g},{b},.08)',
        hovertemplate='%{y:.1f}<extra></extra>',
    ))


# ═══════════════════════════════════════════════════════════════════════════
#  Layout — Premium sidebar + topbar + page content
# ═══════════════════════════════════════════════════════════════════════════

_db_ok = db.db_exists()

sidebar = html.Div(className='sidebar', children=[
    # ── Brand mark ────────────────────────────────────────────────────
    html.Div(className='sidebar-brand', children=[
        html.Div(className='brand-mark', children=[
            html.I(className='fa-solid fa-bolt'),
        ]),
        html.Div(className='brand-copy', children=[
            html.Strong('OptiCloud'),
            html.Span('Cloud Optimizer'),
        ]),
    ]),

    # ── Navigation ────────────────────────────────────────────────────
    html.P('Workspace', className='nav-label'),
    html.Nav([
        dcc.Link([
            html.I(className='fa-solid fa-table-cells-large'),
            html.Span(' Overview'),
        ], href='/overview', className='nav-link'),

        dcc.Link([
            html.I(className='fa-solid fa-chart-line'),
            html.Span(' Metrics'),
        ], href='/metrics', className='nav-link'),

        dcc.Link([
            html.I(className='fa-solid fa-chart-area'),
            html.Span(' Forecasts'),
        ], href='/forecasts', className='nav-link'),

        dcc.Link([
            html.I(className='fa-solid fa-code-branch'),
            html.Span(' Decisions'),
        ], href='/decisions', className='nav-link'),

        dcc.Link([
            html.I(className='fa-solid fa-comment-dots'),
            html.Span(' Explanations'),
        ], href='/explanations', className='nav-link'),
    ]),

    # ── Status panel ──────────────────────────────────────────────────
    html.Div(className='sidebar-status', children=[
        html.Div(id='sb-status-dot',
                 className=f'status-dot{" " if _db_ok else " off"}'),
        html.Div([
            html.Strong(id='sb-status-title',
                        children='All systems operational' if _db_ok else 'No database'),
            html.Span(id='sb-status-sub',
                      children='Pipeline connected' if _db_ok else 'Waiting for metrics.db'),
        ]),
    ]),
])

topbar = html.Div(className='topbar', children=[
    html.Div(className='topbar-left', children=[
        html.Div([
            html.H1(id='page-title', children='Dashboard'),
            html.Div(className='breadcrumb', children=[
                'OptiCloud.ai',
                html.Span('/'),
                html.Span(id='breadcrumb-text', children='Overview'),
            ]),
        ]),
    ]),
    html.Div(className='topbar-right', children=[
        html.Div(
            id='user-role-badge',
            className='env-badge',
            style={'marginRight': '10px'},
            children=[
                html.I(className='fa-solid fa-user-shield'),
                html.Span(id='user-role-text', children='Guest'),
            ],
        ),
        html.Div(className='env-badge', style={'marginRight': '10px'}, children=[
            html.I(className='fa-solid fa-layer-group'),
            html.Span(id='env-badge-text', children='Dry-Run Mode'),
        ]),
        html.Button(
            [html.I(className='fa-solid fa-right-from-bracket'), ' Sign Out'],
            id='logout-btn',
            n_clicks=0,
            style={
                'background': 'rgba(225, 29, 72, 0.08)',
                'color': '#e11d48',
                'border': '1px solid rgba(225, 29, 72, 0.25)',
                'borderRadius': '10px',
                'padding': '7px 14px',
                'fontSize': '12px',
                'fontWeight': '600',
                'cursor': 'pointer',
                'display': 'inline-flex',
                'alignItems': 'center',
                'gap': '6px',
            },
        ),
    ]),
])


def _login_view():
    """Split-screen Enterprise RBAC Sign-In Gate with 3D flipping role/auth portal."""
    return html.Div(
        className='login-shell',
        children=[
            # ── Left Side: Subtle OptiCloud Intro & Capabilities ──
            html.Div(
                className='login-left',
                children=[
                    html.Div(
                        className='login-brand-row',
                        children=[
                            html.Div(className='brand-mark', children=[html.I(className='fa-solid fa-bolt')]),
                            html.Div(
                                className='login-brand-text',
                                children=[
                                    html.Span('OptiCloud.ai', className='login-brand-name'),
                                    html.Span('Autonomous FinOps', className='login-brand-tag'),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className='login-hero-block',
                        children=[
                            html.Div(
                                className='login-eyebrow',
                                children=[
                                    html.Span(className='login-eyebrow-dot'),
                                    'Multi-Agent Cloud Intelligence',
                                ],
                            ),
                            html.H1(
                                className='login-headline',
                                children=[
                                    'Autonomous Cloud ',
                                    html.Br(),
                                    html.Span('Cost & Performance.', className='login-headline-accent'),
                                ],
                            ),
                            html.P(
                                'Self-driving telemetry, predictive forecasting, and human-approved optimization.',
                                className='login-subcopy',
                            ),
                            html.Div(
                                className='login-cap-grid',
                                children=[
                                    html.Div(
                                        className='login-cap-item',
                                        children=[
                                            html.Div(className='login-cap-icon', children=[html.I(className='fa-solid fa-wave-square')]),
                                            html.Div([
                                                html.Div('Live Telemetry', className='login-cap-title'),
                                                html.Div('Real-time anomaly watch', className='login-cap-desc'),
                                            ]),
                                        ],
                                    ),
                                    html.Div(
                                        className='login-cap-item',
                                        children=[
                                            html.Div(className='login-cap-icon purple', children=[html.I(className='fa-solid fa-wand-magic-sparkles')]),
                                            html.Div([
                                                html.Div('Prophet AI', className='login-cap-title'),
                                                html.Div('Predictive load curves', className='login-cap-desc'),
                                            ]),
                                        ],
                                    ),
                                    html.Div(
                                        className='login-cap-item',
                                        children=[
                                            html.Div(className='login-cap-icon green', children=[html.I(className='fa-solid fa-sliders')]),
                                            html.Div([
                                                html.Div('Auto-Optimize', className='login-cap-title'),
                                                html.Div('Safe right-sizing plans', className='login-cap-desc'),
                                            ]),
                                        ],
                                    ),
                                    html.Div(
                                        className='login-cap-item',
                                        children=[
                                            html.Div(className='login-cap-icon orange', children=[html.I(className='fa-solid fa-shield-halved')]),
                                            html.Div([
                                                html.Div('RBAC & Audit', className='login-cap-title'),
                                                html.Div('Guarded dry-run gate', className='login-cap-desc'),
                                            ]),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className='login-left-footer',
                        children=[
                            html.Span(className='login-live-dot'),
                            '5-Agent Pipeline Ready · Zero-Trust Control Plane',
                        ],
                    ),
                ],
            ),

            # ── Right Side: 3D Flipping Role & Sign-In Portal ──
            html.Div(
                className='login-right',
                children=[
                    html.Div(className='login-ambient-orb'),
                    html.Div(
                        className='flip-stage',
                        children=[
                            html.Div(
                                id='login-flip-inner',
                                className='flip-inner',
                                children=[
                                    # Front Face: Who Can Enter Here
                                    html.Div(
                                        className='flip-face flip-front',
                                        children=[
                                            html.Div([
                                                html.Div('Identity & Access', className='portal-kicker'),
                                                html.H2('Who can enter here', className='portal-title'),
                                                html.P('Select your workspace clearance to continue.', className='portal-subtitle'),
                                            ]),
                                            html.Div(
                                                className='role-list',
                                                children=[
                                                    html.Div(
                                                        className='role-item',
                                                        children=[
                                                            html.Div(
                                                                className='role-badge-icon admin',
                                                                children=[html.I(className='fa-solid fa-user-shield')],
                                                            ),
                                                            html.Div([
                                                                html.Div(
                                                                    className='role-name-row',
                                                                    children=[
                                                                        html.Span('SRE Admin', className='role-name'),
                                                                        html.Span('Full Access', className='role-pill'),
                                                                    ],
                                                                ),
                                                                html.Div(
                                                                    'Trigger pipelines, approve recommendations, and execute deployments.',
                                                                    className='role-desc',
                                                                ),
                                                            ]),
                                                        ],
                                                    ),
                                                    html.Div(
                                                        className='role-item',
                                                        children=[
                                                            html.Div(
                                                                className='role-badge-icon viewer',
                                                                children=[html.I(className='fa-solid fa-chart-pie')],
                                                            ),
                                                            html.Div([
                                                                html.Div(
                                                                    className='role-name-row',
                                                                    children=[
                                                                        html.Span('FinOps Viewer', className='role-name'),
                                                                        html.Span('Read-Only', className='role-pill readonly'),
                                                                    ],
                                                                ),
                                                                html.Div(
                                                                    'Inspect live metrics, AI forecasts, decisions, and audit trails.',
                                                                    className='role-desc',
                                                                ),
                                                            ]),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                            html.Button(
                                                ['Enter OptiCloud ', html.I(className='fa-solid fa-arrow-right')],
                                                id='flip-to-login-btn',
                                                className='portal-cta-btn',
                                                n_clicks=0,
                                            ),
                                        ],
                                    ),

                                    # Back Face: Credentials Form
                                    html.Div(
                                        className='flip-face flip-back',
                                        children=[
                                            html.Div([
                                                html.Div(
                                                    className='flip-back-top',
                                                    children=[
                                                        html.Button(
                                                            [html.I(className='fa-solid fa-arrow-left'), ' Roles'],
                                                            id='flip-to-roles-btn',
                                                            className='flip-back-link',
                                                            n_clicks=0,
                                                        ),
                                                        html.Span('RBAC Gate', className='portal-kicker', style={'marginBottom': 0}),
                                                    ],
                                                ),
                                                html.H2('Sign in to OptiCloud', className='portal-title'),
                                                html.P('Enter your operator credentials.', className='portal-subtitle'),
                                                html.Div(
                                                    className='login-field-group',
                                                    children=[
                                                        html.Div([
                                                            html.Label('Username', className='login-field-label'),
                                                            dcc.Input(
                                                                id='login-user',
                                                                type='text',
                                                                placeholder='Enter username',
                                                                className='login-input',
                                                            ),
                                                        ]),
                                                        html.Div([
                                                            html.Label('Password', className='login-field-label'),
                                                            dcc.Input(
                                                                id='login-pass',
                                                                type='password',
                                                                placeholder='Enter password',
                                                                className='login-input',
                                                            ),
                                                        ]),
                                                    ],
                                                ),
                                                html.Div(id='login-error', className='login-error-msg'),
                                            ]),
                                            html.Div([
                                                html.Button(
                                                    [html.I(className='fa-solid fa-shield-halved'), 'Login'],
                                                    id='login-btn',
                                                    className='portal-cta-btn',
                                                    n_clicks=0,
                                                ),
                                                *(
                                                    [
                                                        html.Div(
                                                            className='login-demo-strip',
                                                            style={'marginTop': '14px'},
                                                            children=[
                                                                html.Span('Demo:'),
                                                                html.Code('sre-admin'),
                                                                html.Span('/'),
                                                                html.Code('opticloud-sre-2026'),
                                                                html.Span('·'),
                                                                html.Code('finops-viewer'),
                                                                html.Span('/'),
                                                                html.Code('viewer-2026'),
                                                            ],
                                                        )
                                                    ]
                                                    if os.getenv("OPTICLOUD_SHOW_DEMO_CREDS", "false").lower() == "true"
                                                    else []
                                                ),
                                            ]),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    dcc.Store(id='_'),
    dcc.Store(id='auth-session', storage_type='session', data=None),
    dcc.Store(id='pipeline-trigger', data=0),
    dcc.Store(id='pipeline-state', data=PipelineStage.IDLE.value),
    html.Div(id='auth-root'),
])


# ═══════════════════════════════════════════════════════════════════════════
#  Routing & Global Status
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
#  Authentication & RBAC Gate
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('auth-root', 'children'),
    Input('auth-session', 'data'),
)
def render_auth_root(session):
    user = _resolve_authenticated_user(session)
    if not user:
        return _login_view()
    return html.Div([
        sidebar,
        html.Div(className='main-content', children=[
            topbar,
            html.Div(id='page'),
        ]),
    ])


app.clientside_callback(
    """
    function(toLogin, toRoles) {
        if (!toLogin && !toRoles) {
            return window.dash_clientside.no_update;
        }
        const triggered = window.dash_clientside.callback_context.triggered_id;
        return triggered === 'flip-to-login-btn' ? 'flip-inner is-flipped' : 'flip-inner';
    }
    """,
    Output('login-flip-inner', 'className'),
    Input('flip-to-login-btn', 'n_clicks'),
    Input('flip-to-roles-btn', 'n_clicks'),
    prevent_initial_call=True,
)


@app.callback(
    Output('auth-session', 'data', allow_duplicate=True),
    Output('login-error', 'children'),
    Input('login-btn', 'n_clicks'),
    Input('login-pass', 'n_submit'),
    State('login-user', 'value'),
    State('login-pass', 'value'),
    prevent_initial_call=True,
)
def handle_login(n_clicks, n_submit, username, password):
    if not (n_clicks or n_submit):
        return dash.no_update, ''
    user = authenticate_user(username, password)
    if not user:
        AuditLogger().log_event(
            event_type='security',
            actor=f'Dashboard:{username or "unknown"}',
            action='login',
            approval_status='denied',
            dry_run=True,
            details='Invalid dashboard login attempt',
        )
        return dash.no_update, 'Invalid username or password.'

    if has_request_context():
        flask_session["user"] = user
    AuditLogger().log_event(
        event_type='security',
        actor=f'Dashboard:{user["username"]}',
        action='login',
        approval_status='authenticated',
        dry_run=True,
        details=f'Signed in with role={user["role"]}',
    )
    return user, ''


@app.callback(
    Output('auth-session', 'data', allow_duplicate=True),
    Input('logout-btn', 'n_clicks'),
    State('auth-session', 'data'),
    prevent_initial_call=True,
)
def handle_logout(n_clicks, session):
    if not n_clicks:
        return dash.no_update
    user = _resolve_authenticated_user(session)
    if has_request_context():
        flask_session.pop("user", None)
    if user and user.get('username'):
        AuditLogger().log_event(
            event_type='security',
            actor=f'Dashboard:{user["username"]}',
            action='logout',
            approval_status='signed_out',
            dry_run=True,
            details='User signed out from dashboard',
        )
    return None


@app.callback(
    Output('user-role-text', 'children'),
    Input('auth-session', 'data'),
)
def update_user_badge(session):
    user = _resolve_authenticated_user(session)
    if not user:
        return 'Guest'
    return f'{user.get("username")} · {user.get("label", user.get("role"))}'


# ═══════════════════════════════════════════════════════════════════════════
#  Routing & Global Status
# ═══════════════════════════════════════════════════════════════════════════

_PAGES = {
    '/':             pages.overview,
    '/overview':     pages.overview,
    '/metrics':      pages.metrics_page,
    '/forecasts':    pages.forecasts,
    '/decisions':    pages.decisions_page,
    '/explanations': pages.explanations_page,
}

_TITLES = {
    '/':             ('Dashboard',    'Overview'),
    '/overview':     ('Dashboard',    'Overview'),
    '/metrics':      ('Metrics',      'Metrics'),
    '/forecasts':    ('Forecasts',    'Forecasts'),
    '/decisions':    ('Decisions',    'Decisions'),
    '/explanations': ('Explanations', 'Explanations'),
}


@app.callback(
    Output('page', 'children'),
    Output('page-title', 'children'),
    Output('breadcrumb-text', 'children'),
    Input('url', 'pathname'),
    Input('auth-session', 'data'),
)
def route(path, session):
    user = _resolve_authenticated_user(session)
    can_exec = bool(user and user.get('role') == UserRole.ADMIN.value)
    if path in ('/', '/overview') or path not in _PAGES:
        page_el = pages.overview(can_execute=can_exec)
    else:
        page_el = _PAGES[path]()
    t, b = _TITLES.get(path, ('Dashboard', 'Overview'))
    return page_el, t, b


@app.callback(
    Output('sb-status-dot', 'className'),
    Output('sb-status-title', 'children'),
    Output('sb-status-sub', 'children'),
    Output('env-badge-text', 'children'),
    Input('url', 'pathname'),
    Input('pipeline-trigger', 'data'),
)
def update_global_status(_path, _trigger):
    ok = db.db_exists()
    s = db.summary() if ok else {'dry_run': True, 'metrics': 0}

    dot_cls = 'status-dot' if ok else 'status-dot off'
    st_title = 'All systems operational' if ok else 'No database'
    st_sub = f'{s["metrics"]} metric rows loaded' if ok else 'Waiting for metrics.db'
    env_txt = 'Dry-Run Mode' if s.get('dry_run', True) else 'Live Azure Mode'
    return dot_cls, st_title, st_sub, env_txt


# Sidebar: highlight the active link
app.clientside_callback(
    """function(p) {
        document.querySelectorAll('.nav-link').forEach(function(a) {
            var h = a.getAttribute('href');
            var on = (h === p) || (p === '/' && h === '/overview');
            if (on) a.classList.add('active');
            else    a.classList.remove('active');
        });
        return '';
    }""",
    Output('_', 'data'),
    Input('url', 'pathname'),
)


# ═══════════════════════════════════════════════════════════════════════════
#  Pipeline Runner (Overview Hero Button)
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('pipeline-status', 'children'),
    Output('pipeline-trigger', 'data'),
    Output('pipeline-state', 'data'),
    Input('run-pipeline-btn', 'n_clicks'),
    State('pipeline-trigger', 'data'),
    State('auth-session', 'data'),
    prevent_initial_call=True,
)
def trigger_pipeline(n_clicks, current, session):
    if not n_clicks:
        return '', current or 0, PipelineStage.IDLE.value

    user = _resolve_authenticated_user(session)
    if not user or user.get('role') != UserRole.ADMIN.value:
        actor = f'Dashboard:{(user or {}).get("username", "anonymous")}'
        AuditLogger().log_event(
            event_type='security',
            actor=actor,
            action='run_pipeline',
            approval_status='denied',
            dry_run=True,
            details='RBAC denied: viewer/unauthenticated user attempted pipeline run',
        )
        return html.Span(
            'Access Denied: SRE Admin role required to run pipeline.',
            className='status-pill err',
        ), current or 0, PipelineStage.ERROR.value

    if not _PIPELINE_AVAILABLE or run_pipeline is None:
        return html.Span(
            'Pipeline agents unavailable (check dependencies).',
            className='status-pill err',
        ), current or 0, PipelineStage.ERROR.value

    try:
        res = run_pipeline(
            dry_run=True,
            current_vm_size=None,
            db_path=db._DB,
            actor=f'Dashboard:{user["username"]}',
        )
        if not res.get('ok'):
            return html.Span(
                res.get('error', 'Pipeline did not complete.'),
                className='status-pill warn',
            ), current or 0, PipelineStage.WARNING.value

        dec = res.get('decision', {})
        dep = res.get('deployment', {})
        action = str(dec.get('action', 'hold')).upper()
        dep_status = dep.get('status', 'logged')
        pill = html.Span([
            html.I(className='fa-solid fa-check'),
            f'{action} · Deploy: {dep_status} · Explanation saved',
        ], className='status-pill ok')
        return pill, (current or 0) + 1, PipelineStage.SUCCEEDED.value
    except Exception:
        logger.exception("Dashboard pipeline trigger failed")
        return html.Span(
            'Pipeline failed due to an internal error. Check server logs.',
            className='status-pill err',
        ), current or 0, PipelineStage.ERROR.value


# ═══════════════════════════════════════════════════════════════════════════
#  Shared Explanation Renderer
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_ts(val) -> str:
    """Format a timestamp value into a concise readable UTC string."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return '—'
    if hasattr(val, 'strftime'):
        return val.strftime('%b %d, %Y · %H:%M UTC')
    try:
        ts = pd.to_datetime(val, format='ISO8601', utc=True)
        return ts.strftime('%b %d, %Y · %H:%M UTC')
    except Exception:
        return str(val)


def _render_explanation_card(row: dict, compact: bool = False):
    """Render an AI explanation with full decision, forecast, and LLM telemetry."""
    ctx = row.get('context') if isinstance(row.get('context'), dict) else db._parse_context(row.get('context_json'))
    action = str(row.get('action') or ctx.get('action') or 'hold').lower()
    if action not in ('downsize', 'upsize', 'hold'):
        action = 'hold'

    mode = str(row.get('mode') or db._classify_llm_mode(row.get('llm_model_used'), row.get('narrative'))).lower()
    model = row.get('llm_model_used') or 'offline'
    curr_sz = row.get('current_size') or ctx.get('current_size') or '—'
    rec_sz = row.get('recommended_size') or ctx.get('recommended_size')
    vm_label = f'{curr_sz} → {rec_sz}' if rec_sz else f'{curr_sz} (Held)'

    summary = row.get('summary_one_liner') or f'{action.upper()}: {vm_label}'
    narrative = row.get('narrative') or 'No narrative recorded.'
    reason = row.get('reason') or ctx.get('reason') or ''
    risk = row.get('risk_level') or ctx.get('risk_level') or '—'
    conf = row.get('confidence') or ctx.get('confidence') or '—'
    dep_status = row.get('deploy_status') or row.get('decision_status') or ctx.get('deployment_status') or '—'
    dec_id = row.get('decision_id')

    p_tok = int(row.get('prompt_tokens') or 0)
    c_tok = int(row.get('completion_tokens') or 0)
    tot_tok = p_tok + c_tok
    cost = float(row.get('llm_cost_usd') or 0.0)

    fc_avg = ctx.get('forecast_avg_predicted')
    fc_max = ctx.get('forecast_max_upper')

    chips = []
    if dec_id is not None and not (isinstance(dec_id, float) and pd.isna(dec_id)):
        chips.append(html.Span([html.I(className='fa-solid fa-hashtag'), f'Decision {int(dec_id)}'], className='exp-chip'))
    chips.append(html.Span([html.I(className='fa-solid fa-server'), vm_label], className='exp-chip'))
    chips.append(html.Span([html.I(className='fa-solid fa-shield-halved'), f'Risk: {risk}'], className='exp-chip'))
    chips.append(html.Span([html.I(className='fa-solid fa-gauge-high'), f'Confidence: {conf}'], className='exp-chip'))
    chips.append(html.Span([html.I(className='fa-solid fa-rocket'), f'Deploy: {dep_status}'], className='exp-chip'))
    if fc_avg is not None or fc_max is not None:
        fc_parts = []
        if fc_avg is not None:
            fc_parts.append(f'avg {fc_avg:.1f}%')
        if fc_max is not None:
            fc_parts.append(f'peak {fc_max:.1f}%')
        chips.append(html.Span([html.I(className='fa-solid fa-chart-line'), f'Forecast CPU: {" · ".join(fc_parts)}'], className='exp-chip'))

    meta_items = [
        html.Span([
            html.I(className='fa-solid fa-robot', style={'marginRight': '5px'}),
            f'{model} · {mode} mode',
        ]),
        html.Span(f'Tokens: {tot_tok:,} ({p_tok} in / {c_tok} out)'),
        html.Span(f'Cost: ${cost:.5f}'),
    ]

    children = [
        html.Div(className='exp-header', children=[
            html.Div(className='exp-title-group', children=[
                html.Span(action.upper(), className=f'exp-badge {action}'),
                html.Strong(summary, className='exp-summary'),
            ]),
            html.Div(className='exp-right-meta', children=[
                html.Span(_fmt_ts(row.get('timestamp')), className='exp-time'),
                html.Span(mode.upper(), className=f'exp-mode-pill {mode}'),
            ]),
        ]),
        html.Div(className='exp-chips', children=chips),
        dcc.Markdown(narrative, className='explanation-box explanation-md'),
    ]

    if reason and not compact:
        children.append(html.Div(className='exp-reason-row', children=[
            html.Strong('Optimizer Trigger: '),
            html.Span(reason),
        ]))
    elif reason and compact:
        children.append(html.Div(className='exp-reason-row', children=[
            html.Strong('Trigger: '),
            html.Span(reason),
        ]))

    children.append(html.Div(className='exp-footer', children=meta_items))
    return html.Div(className='exp-card-body', children=children)


# ═══════════════════════════════════════════════════════════════════════════
#  Overview
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('k-sav', 'children'),   Output('k-sav-s', 'children'),
    Output('k-dec', 'children'),   Output('k-dec-s', 'children'),
    Output('k-dep', 'children'),   Output('k-dep-s', 'children'),
    Output('k-cpu', 'children'),   Output('k-cpu-bar', 'children'),
    Output('hs-dec', 'children'),  Output('hs-dep', 'children'),
    Output('hs-sav', 'children'),  Output('hs-cpu', 'children'),
    Output('ov-cpu', 'figure'),
    Output('ov-donut', 'figure'),
    Output('ov-explain', 'children'),
    Output('ov-table', 'children'),
    Input('ov-tick', 'n_intervals'),
    Input('pipeline-trigger', 'data'),
)
def update_overview(_, _trigger):
    s = db.summary()

    # ── KPIs ──────────────────────────────────────────────────────────
    sav   = f'₹{s["savings"]:,.0f}'
    sav_s = html.Span([
        html.I(className='fa-solid fa-arrow-trend-up',
               style={'marginRight': '4px'}),
        f'from {s["down"]} optimisation{"s" if s["down"] != 1 else ""}',
    ], className='positive')

    dec   = str(s['decisions'])
    dec_s = html.Span(f'{s["down"]} down · {s["up"]} up · {s["hold"]} hold')

    dep   = str(s['deploys'])
    dep_ok = s['ok']
    dep_fail = s['fail']
    dep_s = html.Span([
        html.Span(f'{dep_ok} ok', className='positive'),
        f' · {dep_fail} failed',
    ])

    avg_cpu = s['avg_cpu']
    cpu_text = f'{avg_cpu}%'
    cpu_bar = html.Div(className='action-meter', children=[
        html.I(style={'width': f'{min(avg_cpu, 100)}%'}),
    ])

    # ── Hero stats ────────────────────────────────────────────────────
    hs_dec = str(s['decisions'])
    hs_dep = str(s['deploys'])
    hs_sav = f'₹{s["savings"]:,.0f}'
    hs_cpu = f'{avg_cpu}%'

    # ── CPU chart ─────────────────────────────────────────────────────
    df = db.metrics(24)
    if df.empty:
        cpu_fig = _empty_fig()
    else:
        cpu_fig = _fig(showlegend=False,
                       yaxis_title='%', yaxis_range=[0, 100])
        _area(cpu_fig, df, 'cpu_percent', CYA)

    # ── Donut ─────────────────────────────────────────────────────────
    vals = [s['down'], s['up'], s['hold']]
    if any(vals):
        total = sum(vals)
        donut = go.Figure(go.Pie(
            values=vals,
            labels=['Downsize', 'Upsize', 'Hold'],
            marker=dict(colors=[GRN, ORG, PUR],
                        line=dict(color='rgba(250,248,245,.92)', width=2)),
            hole=.65, textinfo='label+value',
            textfont=dict(size=11, color='#59534d',
                          family='DM Sans, sans-serif'),
            hovertemplate='%{label}: %{value}<extra></extra>',
        ))
        donut.update_layout(**_L, showlegend=False)
        donut.add_annotation(
            text=f'<b>{total}</b>', x=.5, y=.5,
            font=dict(size=22, color='#22201e',
                      family='DM Sans, sans-serif'),
            showarrow=False,
        )
    else:
        donut = _empty_fig('No decisions yet')

    # ── Latest AI Explanation ─────────────────────────────────────────
    latest_exp = db.latest_explanation()
    if latest_exp:
        ov_exp = _render_explanation_card(latest_exp, compact=True)
    else:
        ov_exp = html.Div(className='empty-state', children=[
            html.P(
                'No AI explanations recorded yet — click "Run AI Pipeline" above to generate one.',
                style={'color': '#857d75'},
            ),
        ])

    # ── Recent decisions table ────────────────────────────────────────
    ddf = db.decisions(5)
    if ddf.empty:
        tbl = html.Div(className='empty-state', children=[
            html.P('No decisions yet', style={'color': '#857d75'}),
        ])
    else:
        hdr = html.Thead(html.Tr([
            html.Th(c) for c in ['Time', 'Action', 'From', '', 'To', 'Savings']
        ]))
        rows = []
        for _, r in ddf.iterrows():
            ac  = r['action']
            clr = GRN if ac == 'downsize' else ORG if ac == 'upsize' else PUR
            sv  = r.get('estimated_monthly_savings', 0) or 0
            rows.append(html.Tr([
                html.Td(r['timestamp'].strftime('%b %d, %H:%M')),
                html.Td(ac, style={'color': clr, 'fontWeight': '600'}),
                html.Td(r.get('current_size', '—') or '—'),
                html.Td('→', style={'color': '#857d75', 'textAlign': 'center'}),
                html.Td(r.get('recommended_size', '—') or '—'),
                html.Td(f'₹{sv:,.0f}' if sv else '—',
                        style={'color': GRN} if sv else {}),
            ]))
        tbl = html.Table(className='data-table',
                         children=[hdr, html.Tbody(rows)])

    return (sav, sav_s, dec, dec_s, dep, dep_s, cpu_text, cpu_bar,
            hs_dec, hs_dep, hs_sav, hs_cpu,
            cpu_fig, donut, ov_exp, tbl)


# ═══════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('m-cpu',  'figure'), Output('m-mem',  'figure'),
    Output('m-disk', 'figure'), Output('m-net', 'figure'),
    Input('m-range', 'value'),
)
def update_metrics(hours):
    df = db.metrics(hours)
    if df.empty:
        e = _empty_fig()
        return e, e, e, e

    # CPU
    f1 = _fig(showlegend=False, yaxis_title='%', yaxis_range=[0, 100])
    _area(f1, df, 'cpu_percent', CYA)

    # Memory (bytes → GB)
    mem = df.copy()
    mem['mem_gb'] = mem['available_memory'].fillna(0) / (1024 ** 3)
    f2 = _fig(showlegend=False, yaxis_title='GB')
    _area(f2, mem, 'mem_gb', color=PUR)

    # Disk I/O
    f3 = _fig(yaxis_title='ops/s')
    f3.add_trace(go.Scatter(
        x=df['timestamp'], y=df['disk_read_ops'], name='Read',
        mode='lines', line=dict(color=CYA, width=2, shape='spline'),
        hovertemplate='Read: %{y:.0f}<extra></extra>',
    ))
    f3.add_trace(go.Scatter(
        x=df['timestamp'], y=df['disk_write_ops'], name='Write',
        mode='lines', line=dict(color=ORG, width=2, shape='spline'),
        hovertemplate='Write: %{y:.0f}<extra></extra>',
    ))

    # Network (bytes → MB)
    net = df.copy()
    net['in_mb']  = net['network_in_bytes'].fillna(0) / (1024 ** 2)
    net['out_mb'] = net['network_out_bytes'].fillna(0) / (1024 ** 2)
    f4 = _fig(yaxis_title='MB')
    f4.add_trace(go.Scatter(
        x=net['timestamp'], y=net['in_mb'], name='In',
        mode='lines', line=dict(color=GRN, width=2, shape='spline'),
        hovertemplate='In: %{y:.1f} MB<extra></extra>',
    ))
    f4.add_trace(go.Scatter(
        x=net['timestamp'], y=net['out_mb'], name='Out',
        mode='lines', line=dict(color=RED, width=2, shape='spline'),
        hovertemplate='Out: %{y:.1f} MB<extra></extra>',
    ))

    return f1, f2, f3, f4


# ═══════════════════════════════════════════════════════════════════════════
#  Forecasts (Prophet ML via ForecastAgent, with rolling-avg fallback)
# ═══════════════════════════════════════════════════════════════════════════

def _scale_factor(metric: str) -> float:
    if metric == 'available_memory':
        return 1.0 / (1024 ** 3)
    if 'network' in metric:
        return 1.0 / (1024 ** 2)
    return 1.0


@app.callback(
    Output('f-chart', 'figure'),
    Output('f-avg', 'children'), Output('f-min', 'children'),
    Output('f-max', 'children'), Output('f-std', 'children'),
    Output('f-badge', 'children'),
    Input('f-metric', 'value'),
)
def update_forecast(metric):
    def _badge(mode: ForecastChartMode, text: str):
        icon = 'fa-brain' if mode == ForecastChartMode.PROPHET_ML else 'fa-chart-line'
        return [
            html.I(className=f'fa-solid {icon}', style={'marginRight': '5px'}),
            text,
        ]

    df = db.metrics(0)
    if df.empty or metric not in df.columns:
        return (
            _empty_fig(), '—', '—', '—', '—',
            _badge(ForecastChartMode.NO_DATA, 'No Data'),
        )

    series = df[metric].dropna()
    if series.empty:
        return (
            _empty_fig(), '—', '—', '—', '—',
            _badge(ForecastChartMode.NO_DATA, 'No Data'),
        )

    scale = _scale_factor(metric)
    vals = series * scale
    avg = f'{vals.mean():.1f}'
    mn  = f'{vals.min():.1f}'
    mx  = f'{vals.max():.1f}'
    std = f'{vals.std():.1f}'

    # Try real ForecastAgent (Prophet)
    fallback_reason = None
    if _PIPELINE_AVAILABLE and LocalMonitor is not None and ForecastAgent is not None:
        try:
            monitor = LocalMonitor(db_path=db._DB)
            forecaster = ForecastAgent(monitor, lookback_hours=48)
            fc_res = forecaster.get_forecast(metric, horizon_hours=6)
            fc = fc_res.get('forecast', pd.DataFrame())
            hist = fc_res.get('history', pd.DataFrame())

            if not fc.empty and not hist.empty:
                anom_res = forecaster.detect_anomalies(metric, lookback_hours=48)
                anomalies = anom_res.get('anomalies', pd.DataFrame())
                anom_cnt = anom_res.get('anomaly_count', 0)

                fig = _fig(showlegend=True)

                # 95% confidence band
                fig.add_trace(go.Scatter(
                    x=fc['ds'], y=fc['yhat_upper'] * scale,
                    mode='lines', line=dict(width=0),
                    showlegend=False, hoverinfo='skip',
                ))
                fig.add_trace(go.Scatter(
                    x=fc['ds'], y=fc['yhat_lower'] * scale,
                    name='95% Confidence',
                    mode='lines', line=dict(width=0),
                    fill='tonexty', fillcolor='rgba(44,42,41,.09)',
                    hoverinfo='skip',
                ))

                # Actual history
                fig.add_trace(go.Scatter(
                    x=hist['ds'], y=hist['y'] * scale, name='Actual',
                    mode='lines', line=dict(color='#857d75', width=1.4),
                    opacity=.75, hovertemplate='%{y:.1f}<extra></extra>',
                ))

                # Prophet forecast line
                fig.add_trace(go.Scatter(
                    x=fc['ds'], y=fc['yhat'] * scale, name='Prophet Forecast',
                    mode='lines', line=dict(color=CYA, width=2.4, shape='spline'),
                    hovertemplate='Forecast: %{y:.1f}<extra></extra>',
                ))

                # Anomalies
                if not anomalies.empty:
                    fig.add_trace(go.Scatter(
                        x=anomalies['ds'], y=anomalies['y'] * scale,
                        name=f'Anomalies ({anom_cnt})',
                        mode='markers',
                        marker=dict(color=RED, size=6, symbol='circle'),
                        hovertemplate='Anomaly: %{y:.1f}<extra></extra>',
                    ))

                return (
                    fig, avg, mn, mx, std,
                    _badge(
                        ForecastChartMode.PROPHET_ML,
                        f'Prophet ML · {anom_cnt} anomalies (48 h)',
                    ),
                )
            fallback_reason = fc_res.get('error', 'insufficient history')
        except Exception as exc:
            logger.warning("Prophet forecast fallback for %s: %s", metric, exc)
            fallback_reason = 'Prophet error'
    else:
        fallback_reason = 'Prophet unavailable'

    # Fallback: historical + 1h rolling mean
    plot = df.loc[series.index].copy()
    plot['value'] = vals.values
    plot['rolling'] = plot['value'].rolling(12, min_periods=1).mean()

    fig = _fig(showlegend=True)
    fig.add_trace(go.Scatter(
        x=plot['timestamp'], y=plot['value'], name='Actual',
        mode='lines', line=dict(color=CYA, width=1), opacity=.35,
        hovertemplate='%{y:.1f}<extra></extra>',
    ))
    fig.add_trace(go.Scatter(
        x=plot['timestamp'], y=plot['rolling'], name='Trend (1 h avg)',
        mode='lines', line=dict(color=CYA, width=2.5, shape='spline'),
        hovertemplate='%{y:.1f}<extra></extra>',
    ))

    badge_label = f'Rolling Avg ({fallback_reason})' if fallback_reason else 'Rolling Avg'
    return (
        fig, avg, mn, mx, std,
        _badge(ForecastChartMode.ROLLING_AVG_FALLBACK, badge_label),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Decisions
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('d-table', 'data'),
    Output('d-table', 'selected_rows'),
    Input('d-filter', 'value'),
    Input('pipeline-trigger', 'data'),
)
def update_decisions(action_filter, _trigger):
    df = db.decisions()
    if df.empty:
        return [], []
    if action_filter != 'all':
        df = df[df['action'] == action_filter]
    if df.empty:
        return [], []

    df['time_fmt'] = df['timestamp'].dt.strftime('%b %d, %H:%M')
    sav = df['estimated_monthly_savings'].fillna(0)
    df['savings_fmt'] = sav.apply(lambda x: f'₹{x:,.0f}' if x else '—')

    return df.to_dict('records'), [0]


@app.callback(
    Output('d-detail',  'style'),
    Output('d-summary', 'children'),
    Output('d-reason',  'children'),
    Output('d-explain', 'children'),
    Output('d-meta',    'children'),
    Input('d-table', 'selected_rows'),
    Input('d-table', 'data'),
)
def show_explanation(sel, data):
    hide = {'marginTop': '16px', 'display': 'none'}
    if not sel or not data or sel[0] >= len(data):
        return hide, '', '', '', ''

    row    = data[sel[0]]
    reason = row.get('reason', '') or ''
    did    = row.get('id')

    exp = db.explanation(did) if did else None
    if exp:
        text = exp['text']
        summary = html.Span(exp['summary'], className='confidence-badge') if exp.get('summary') else ''
        p_tok = exp.get('prompt_tokens', 0)
        c_tok = exp.get('completion_tokens', 0)
        tok_part = f'  ·  Tokens: {p_tok + c_tok:,} ({p_tok} in / {c_tok} out)' if (p_tok or c_tok) else ''
        cost_part = f'  ·  LLM cost: ${exp["cost_usd"]:.5f}' if exp.get('cost_usd') else ''
        meta = html.Span([
            html.I(className='fa-solid fa-robot',
                   style={'marginRight': '5px'}),
            f'{exp["model"]}  ·  {exp["mode"]} mode{tok_part}{cost_part}',
        ])
    else:
        text = 'No AI explanation available for this decision.'
        summary = ''
        meta = ''

    show = {'marginTop': '16px', 'display': 'block'}
    return show, summary, reason, text, meta


# ═══════════════════════════════════════════════════════════════════════════
#  Explanations
# ═══════════════════════════════════════════════════════════════════════════

@app.callback(
    Output('ex-total', 'children'),  Output('ex-total-s', 'children'),
    Output('ex-model', 'children'),  Output('ex-model-s', 'children'),
    Output('ex-tokens', 'children'), Output('ex-tokens-s', 'children'),
    Output('ex-cost', 'children'),   Output('ex-cost-s', 'children'),
    Output('ex-feed', 'children'),
    Input('ex-action-filter', 'value'),
    Input('ex-mode-filter', 'value'),
    Input('ex-tick', 'n_intervals'),
    Input('pipeline-trigger', 'data'),
)
def update_explanations(action_filter, mode_filter, _, _trigger):
    stats = db.explanation_stats()
    total_cnt = stats['total']
    tot_tokens = stats['total_prompt_tokens'] + stats['total_completion_tokens']
    avg_cost = (stats['total_cost_usd'] / total_cnt) if total_cnt else 0.0

    k_total = str(total_cnt)
    k_total_s = f'{stats["live_count"]} live · {stats["offline_count"]} offline'
    if stats['error_count']:
        k_total_s += f' · {stats["error_count"]} error'

    k_model = stats['latest_model']
    k_model_s = f'Latest mode: {stats["latest_mode"]}'

    k_tokens = f'{tot_tokens:,}'
    k_tokens_s = f'{stats["total_prompt_tokens"]:,} prompt · {stats["total_completion_tokens"]:,} completion'

    k_cost = f'${stats["total_cost_usd"]:.5f}'
    k_cost_s = f'Avg ${avg_cost:.5f} / explanation'

    df = db.explanations(50)
    if df.empty:
        feed = html.Div(className='panel', children=[
            html.Div(className='empty-state', children=[
                html.H3('No AI explanations recorded yet'),
                html.P('Run the AI pipeline from Overview or via `python config/app.py` to generate audit narratives.'),
            ]),
        ])
        return k_total, k_total_s, k_model, k_model_s, k_tokens, k_tokens_s, k_cost, k_cost_s, feed

    if action_filter and action_filter != 'all':
        df = df[df['action'].fillna('').str.lower() == action_filter]
    if mode_filter and mode_filter != 'all':
        df = df[df['mode'].fillna('').str.lower() == mode_filter]

    if df.empty:
        feed = html.Div(className='panel', children=[
            html.Div(className='empty-state', children=[
                html.H3('No explanations match the selected filters'),
                html.P('Try resetting Action or Mode to All.'),
            ]),
        ])
        return k_total, k_total_s, k_model, k_model_s, k_tokens, k_tokens_s, k_cost, k_cost_s, feed

    cards = [
        html.Div(
            className='panel exp-card',
            children=[_render_explanation_card(row.to_dict(), compact=False)],
        )
        for _, row in df.iterrows()
    ]
    feed = html.Div(className='exp-feed', children=cards)

    return k_total, k_total_s, k_model, k_model_s, k_tokens, k_tokens_s, k_cost, k_cost_s, feed


# ═══════════════════════════════════════════════════════════════════════════
#  Run
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(
        debug=os.getenv("DASH_DEBUG", "false").lower() == "true",
        port=int(os.getenv("PORT", "8050")),
    )
