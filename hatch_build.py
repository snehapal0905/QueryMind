"""Bundle the built web app into the wheel."""
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WebAppHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return  # a checkout serves frontend/dist directly
        dist = Path(self.root) / "frontend" / "dist"
        if (dist / "index.html").is_file():
            build_data["force_include"][str(dist)] = "app/_data/web"
        else:
            self.app.display_warning("frontend/dist not found: the package will have the API, CLI and MCP server "
                                     "but no web pages. Run `npm ci && npm run build` in frontend/ first.")
