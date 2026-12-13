# Configuration file for the Sphinx documentation builder.

project = "深入理解 GPU"
copyright = "2026, GPU Internal"
author = "GPU Internal"

release = "0.1.0"

extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
    "sphinxcontrib.mermaid",
]

autosectionlabel_maxdepth = 1

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

language = "zh_CN"

# -- Options for HTML output -------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": 3,
}
html_static_path = ["_static"]

# -- Options for todo --------------------------------------------------------
todo_include_todos = True

# -- MathJax 本地资源 --------------------------------------------------------
# 本地阅读时字体由 web/serve.py 从 /web/assets/mathjax/ 提供，避免访问 CDN；
# GitHub Actions 构建（GITHUB_ACTIONS 由 Actions 自动设置）下该路径不存在，回退到 CDN。
import os

if not os.environ.get("GITHUB_ACTIONS"):
    mathjax4_config = {
        "chtml": {
            "fontURL": "/web/assets/mathjax/font/chtml/woff2",
            "dynamicPrefix": "/web/assets/mathjax/font/chtml/dynamic",
        },
    }
