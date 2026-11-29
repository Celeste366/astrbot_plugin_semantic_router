PLUGIN_NAME = "astrbot_plugin_semantic_router"
META_NAME = "search_tools"
META_ID = f"tool:{META_NAME}"
BASELINE_KEY = "_sr_baseline_prompt"
TURN_KEY = "_sr_turn_state"
FILE_READ = "astrbot_file_read_tool"
SHELL = "astrbot_execute_shell"
PYTHON = "astrbot_execute_python"
WAKE_MARKERS = (
    "awakened by a scheduled cron job",
    "awakened by the completion of a background task",
)
