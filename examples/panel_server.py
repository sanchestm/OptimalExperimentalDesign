"""Launch the local Panel app.

Run:
    panel serve examples/panel_server.py --show
"""
from doebayesopt.panel_app import create_panel_app

app = create_panel_app()
