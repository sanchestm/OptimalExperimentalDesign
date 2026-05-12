"""Launch the notebook widget app.

Run in Jupyter:
    %pip install -e .[interactive]
    from doebayesopt.interactive import launch_widgets
    app = launch_widgets()
"""
from doebayesopt.interactive import launch_widgets

app = launch_widgets()
