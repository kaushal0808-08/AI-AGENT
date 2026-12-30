"""
Basic tools that can be used by the AI agent
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any

logger = logging.getLogger(__name__)


def get_current_time(params: Dict[str, Any]) -> str:
    """Get the current time"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def string_length(params: Dict[str, Any]) -> int:
    """Calculate the length of a string"""
    text = params.get("text", "")
    return len(text)


def reverse_string(params: Dict[str, Any]) -> str:
    """Reverse a string"""
    text = params.get("text", "")
    return text[::-1]


def word_count(params: Dict[str, Any]) -> Dict[str, Any]:
    """Count words in text"""
    text = params.get("text", "")
    words = text.split()
    return {
        "word_count": len(words),
        "character_count": len(text),
        "character_count_no_spaces": len(text.replace(" ", ""))
    }


def json_formatter(params: Dict[str, Any]) -> str:
    """Format JSON data"""
    data = params.get("data", {})
    indent = params.get("indent", 2)
    return json.dumps(data, indent=indent, ensure_ascii=False)


def list_operations(params: Dict[str, Any]) -> Any:
    """Perform operations on lists"""
    operation = params.get("operation", "sum")
    items = params.get("items", [])

    operations = {
        "sum": lambda lst: sum(lst) if all(isinstance(x, (int, float)) for x in lst) else "Error: Non-numeric values",
        "average": lambda lst: sum(lst) / len(lst) if lst and all(isinstance(x, (int, float)) for x in lst) else "Error",
        "max": lambda lst: max(lst) if lst else None,
        "min": lambda lst: min(lst) if lst else None,
        "sort": lambda lst: sorted(lst),
        "reverse": lambda lst: list(reversed(lst)),
        "unique": lambda lst: list(set(lst)),
        "count": lambda lst: len(lst)
    }

    if operation in operations:
        try:
            return operations[operation](items)
        except Exception as e:
            return f"Error: {str(e)}"
    else:
        return f"Unknown operation: {operation}"


# Tool registry for easy access
BASIC_TOOLS = {
    "get_current_time": {
        "function": get_current_time,
        "description": "Get the current date and time",
        "parameters": {}
    },
    "string_length": {
        "function": string_length,
        "description": "Calculate the length of a string",
        "parameters": {"text": {"type": "string", "required": True}}
    },
    "reverse_string": {
        "function": reverse_string,
        "description": "Reverse a string",
        "parameters": {"text": {"type": "string", "required": True}}
    },
    "word_count": {
        "function": word_count,
        "description": "Count words and characters in text",
        "parameters": {"text": {"type": "string", "required": True}}
    },
    "json_formatter": {
        "function": json_formatter,
        "description": "Format JSON data with proper indentation",
        "parameters": {
            "data": {"type": "object", "required": True},
            "indent": {"type": "integer", "default": 2}
        }
    },
    "list_operations": {
        "function": list_operations,
        "description": "Perform operations on lists (sum, average, max, min, sort, etc.)",
        "parameters": {
            "operation": {
                "type": "string",
                "enum": ["sum", "average", "max", "min", "sort", "reverse", "unique", "count"],
                "required": True
            },
            "items": {"type": "array", "required": True}
        }
    }
}


if __name__ == "__main__":
    # Test the tools
    print("Current time:", get_current_time({}))
    print("String length:", string_length({"text": "Hello, World!"}))
    print("Reversed:", reverse_string({"text": "Hello"}))
    print("Word count:", word_count({"text": "This is a test sentence"}))
    print("List sum:", list_operations({"operation": "sum", "items": [1, 2, 3, 4, 5]}))
