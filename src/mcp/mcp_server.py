"""
MCP (Model Context Protocol) Server Implementation
Enables AI agents to interact with external tools and data sources.

The Model Context Protocol is a standard for connecting AI agents to:
- External APIs
- Databases
- File systems
- Tools and utilities
- Real-time data sources
"""

import json
import logging
from typing import Dict, Any, List, Callable, Optional
from datetime import datetime
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ToolType(Enum):
    """Types of tools available in MCP"""
    FUNCTION = "function"
    API = "api"
    DATABASE = "database"
    FILE_SYSTEM = "file_system"
    RESOURCE = "resource"


class MCPTool:
    """Represents a tool available through MCP"""

    def __init__(
        self,
        name: str,
        description: str,
        tool_type: ToolType,
        handler: Callable,
        parameters: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.description = description
        self.tool_type = tool_type
        self.handler = handler
        self.parameters = parameters or {}
        self.usage_count = 0
        self.created_at = datetime.now().isoformat()

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the tool with given parameters"""
        try:
            self.usage_count += 1
            result = self.handler(params)
            return {
                "success": True,
                "result": result,
                "tool": self.name,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error executing tool {self.name}: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "tool": self.name,
                "timestamp": datetime.now().isoformat()
            }

    def to_dict(self) -> Dict[str, Any]:
        """Convert tool to dictionary representation"""
        return {
            "name": self.name,
            "description": self.description,
            "type": self.tool_type.value,
            "parameters": self.parameters,
            "usage_count": self.usage_count
        }


class MCPResource:
    """Represents a resource (data source) available through MCP"""

    def __init__(
        self,
        uri: str,
        name: str,
        description: str,
        mime_type: str,
        fetch_handler: Callable
    ):
        self.uri = uri
        self.name = name
        self.description = description
        self.mime_type = mime_type
        self.fetch_handler = fetch_handler
        self.access_count = 0

    def fetch(self) -> Dict[str, Any]:
        """Fetch the resource"""
        try:
            self.access_count += 1
            data = self.fetch_handler()
            return {
                "success": True,
                "uri": self.uri,
                "data": data,
                "mime_type": self.mime_type,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error fetching resource {self.uri}: {str(e)}")
            return {
                "success": False,
                "uri": self.uri,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }


class MCPServer:
    """
    MCP Server that manages tools and resources for AI agents.

    The server provides:
    - Tool registration and execution
    - Resource management
    - Request/response handling
    - Logging and monitoring
    """

    def __init__(self, name: str = "MCP-Server"):
        self.name = name
        self.tools: Dict[str, MCPTool] = {}
        self.resources: Dict[str, MCPResource] = {}
        self.request_log: List[Dict] = []
        self.started_at = datetime.now().isoformat()
        logger.info(f"MCP Server '{name}' initialized")

    def register_tool(
        self,
        name: str,
        description: str,
        handler: Callable,
        tool_type: ToolType = ToolType.FUNCTION,
        parameters: Optional[Dict[str, Any]] = None
    ):
        """Register a new tool"""
        tool = MCPTool(
            name=name,
            description=description,
            tool_type=tool_type,
            handler=handler,
            parameters=parameters
        )
        self.tools[name] = tool
        logger.info(f"Tool registered: {name} ({tool_type.value})")

    def register_resource(
        self,
        uri: str,
        name: str,
        description: str,
        mime_type: str,
        fetch_handler: Callable
    ):
        """Register a new resource"""
        resource = MCPResource(
            uri=uri,
            name=name,
            description=description,
            mime_type=mime_type,
            fetch_handler=fetch_handler
        )
        self.resources[uri] = resource
        logger.info(f"Resource registered: {uri}")

    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools"""
        return [tool.to_dict() for tool in self.tools.values()]

    def list_resources(self) -> List[Dict[str, Any]]:
        """List all available resources"""
        return [
            {
                "uri": res.uri,
                "name": res.name,
                "description": res.description,
                "mime_type": res.mime_type,
                "access_count": res.access_count
            }
            for res in self.resources.values()
        ]

    def call_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool by name"""
        logger.info(f"Tool call: {tool_name}")

        if tool_name not in self.tools:
            error_response = {
                "success": False,
                "error": f"Tool '{tool_name}' not found",
                "available_tools": list(self.tools.keys()),
                "timestamp": datetime.now().isoformat()
            }
            self._log_request("tool_call", tool_name, parameters, error_response)
            return error_response

        tool = self.tools[tool_name]
        result = tool.execute(parameters)
        self._log_request("tool_call", tool_name, parameters, result)

        return result

    def fetch_resource(self, uri: str) -> Dict[str, Any]:
        """Fetch a resource by URI"""
        logger.info(f"Resource fetch: {uri}")

        if uri not in self.resources:
            error_response = {
                "success": False,
                "error": f"Resource '{uri}' not found",
                "available_resources": list(self.resources.keys()),
                "timestamp": datetime.now().isoformat()
            }
            self._log_request("resource_fetch", uri, {}, error_response)
            return error_response

        resource = self.resources[uri]
        result = resource.fetch()
        self._log_request("resource_fetch", uri, {}, result)

        return result

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle a generic MCP request

        Request format:
        {
            "type": "tool_call" | "resource_fetch" | "list_tools" | "list_resources",
            "target": "tool_name" | "resource_uri",
            "parameters": {...}
        }
        """
        request_type = request.get("type")

        if request_type == "tool_call":
            return self.call_tool(
                request.get("target"),
                request.get("parameters", {})
            )

        elif request_type == "resource_fetch":
            return self.fetch_resource(request.get("target"))

        elif request_type == "list_tools":
            return {
                "success": True,
                "tools": self.list_tools(),
                "timestamp": datetime.now().isoformat()
            }

        elif request_type == "list_resources":
            return {
                "success": True,
                "resources": self.list_resources(),
                "timestamp": datetime.now().isoformat()
            }

        else:
            return {
                "success": False,
                "error": f"Unknown request type: {request_type}",
                "timestamp": datetime.now().isoformat()
            }

    def _log_request(
        self,
        request_type: str,
        target: str,
        parameters: Dict[str, Any],
        response: Dict[str, Any]
    ):
        """Log a request for monitoring"""
        log_entry = {
            "type": request_type,
            "target": target,
            "parameters": parameters,
            "response": response,
            "timestamp": datetime.now().isoformat()
        }
        self.request_log.append(log_entry)

        # Keep log size manageable
        if len(self.request_log) > 1000:
            self.request_log = self.request_log[-1000:]

    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics"""
        return {
            "server_name": self.name,
            "started_at": self.started_at,
            "total_tools": len(self.tools),
            "total_resources": len(self.resources),
            "total_requests": len(self.request_log),
            "tool_usage": {
                name: tool.usage_count
                for name, tool in self.tools.items()
            },
            "resource_usage": {
                uri: resource.access_count
                for uri, resource in self.resources.items()
            }
        }

    def export_config(self, filepath: str):
        """Export server configuration"""
        config = {
            "name": self.name,
            "tools": self.list_tools(),
            "resources": self.list_resources(),
            "stats": self.get_stats()
        }

        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Configuration exported to {filepath}")


# Example tool implementations
def example_calculator(params: Dict[str, Any]) -> Any:
    """Simple calculator tool"""
    operation = params.get("operation")
    a = params.get("a", 0)
    b = params.get("b", 0)

    operations = {
        "add": lambda x, y: x + y,
        "subtract": lambda x, y: x - y,
        "multiply": lambda x, y: x * y,
        "divide": lambda x, y: x / y if y != 0 else "Error: Division by zero"
    }

    if operation in operations:
        return operations[operation](a, b)
    else:
        return f"Unknown operation: {operation}"


def example_weather(params: Dict[str, Any]) -> Any:
    """Mock weather tool"""
    location = params.get("location", "Unknown")
    return {
        "location": location,
        "temperature": 72,
        "condition": "Sunny",
        "note": "This is mock data"
    }


def example_search(params: Dict[str, Any]) -> Any:
    """Mock search tool"""
    query = params.get("query", "")
    return {
        "query": query,
        "results": [
            {"title": f"Result 1 for '{query}'", "url": "https://example.com/1"},
            {"title": f"Result 2 for '{query}'", "url": "https://example.com/2"}
        ],
        "note": "This is mock data"
    }


if __name__ == "__main__":
    # Example usage
    server = MCPServer("Demo-MCP-Server")

    # Register tools
    server.register_tool(
        name="calculator",
        description="Perform basic arithmetic operations",
        handler=example_calculator,
        tool_type=ToolType.FUNCTION,
        parameters={
            "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]},
            "a": {"type": "number"},
            "b": {"type": "number"}
        }
    )

    server.register_tool(
        name="weather",
        description="Get weather information for a location",
        handler=example_weather,
        tool_type=ToolType.API,
        parameters={
            "location": {"type": "string"}
        }
    )

    server.register_tool(
        name="search",
        description="Search for information",
        handler=example_search,
        tool_type=ToolType.API,
        parameters={
            "query": {"type": "string"}
        }
    )

    # Test the server
    result = server.call_tool("calculator", {"operation": "add", "a": 5, "b": 3})
    print(json.dumps(result, indent=2))

    # List available tools
    tools = server.list_tools()
    print("\nAvailable tools:")
    print(json.dumps(tools, indent=2))

    # Get stats
    stats = server.get_stats()
    print("\nServer stats:")
    print(json.dumps(stats, indent=2))
