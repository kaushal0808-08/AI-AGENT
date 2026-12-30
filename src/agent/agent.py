"""
Core Agentic AI Framework
A simple but complete implementation of an AI agent with reasoning and action capabilities.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Agent:
    """
    Core Agent class implementing the ReAct (Reasoning + Acting) pattern.

    The agent can:
    - Reason about tasks
    - Use tools to accomplish goals
    - Maintain conversation memory
    - Make decisions based on context
    """

    def __init__(self, name: str, system_prompt: str, tools: Optional[List[Dict]] = None):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.memory = []
        self.tool_registry: Dict[str, Callable] = {}
        logger.info(f"Agent '{name}' initialized with {len(self.tools)} tools")

    def register_tool(self, name: str, function: Callable, description: str):
        """Register a tool that the agent can use"""
        self.tool_registry[name] = function
        self.tools.append({
            "name": name,
            "description": description,
            "function": function
        })
        logger.info(f"Tool '{name}' registered")

    def think(self, task: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Reasoning phase: Analyze the task and decide on actions

        In a real implementation, this would call an LLM API (Claude, GPT, etc.)
        For this demo, we implement simple rule-based reasoning.
        """
        logger.info(f"Agent thinking about: {task}")

        # Store in memory
        self.memory.append({
            "type": "task",
            "content": task,
            "timestamp": datetime.now().isoformat(),
            "context": context
        })

        # Simple reasoning logic
        reasoning = {
            "task": task,
            "thought_process": f"Analyzing task: {task}",
            "available_tools": [tool["name"] for tool in self.tools],
            "context": context or {},
            "timestamp": datetime.now().isoformat()
        }

        # Determine which tools to use
        selected_tools = self._select_tools(task)
        reasoning["selected_tools"] = selected_tools

        return reasoning

    def _select_tools(self, task: str) -> List[str]:
        """Simple tool selection based on keywords in task"""
        selected = []
        task_lower = task.lower()

        for tool in self.tools:
            tool_name = tool["name"].lower()
            # Simple keyword matching
            if any(keyword in task_lower for keyword in tool_name.split("_")):
                selected.append(tool["name"])

        return selected

    def act(self, action: str, parameters: Optional[Dict] = None) -> Any:
        """
        Action phase: Execute a tool or action

        Args:
            action: Name of the tool to execute
            parameters: Parameters to pass to the tool
        """
        logger.info(f"Agent executing action: {action}")

        if action not in self.tool_registry:
            error_msg = f"Tool '{action}' not found in registry"
            logger.error(error_msg)
            return {"error": error_msg}

        try:
            result = self.tool_registry[action](parameters or {})

            # Store action in memory
            self.memory.append({
                "type": "action",
                "action": action,
                "parameters": parameters,
                "result": result,
                "timestamp": datetime.now().isoformat()
            })

            logger.info(f"Action '{action}' completed successfully")
            return result

        except Exception as e:
            error_msg = f"Error executing {action}: {str(e)}"
            logger.error(error_msg)
            return {"error": error_msg}

    def run(self, task: str, context: Optional[Dict] = None, max_iterations: int = 5) -> Dict[str, Any]:
        """
        Main agent loop: Think -> Act -> Observe cycle

        Args:
            task: The task to accomplish
            context: Additional context for the task
            max_iterations: Maximum number of think-act cycles
        """
        logger.info(f"Agent starting task: {task}")

        results = {
            "task": task,
            "iterations": [],
            "final_result": None,
            "status": "running"
        }

        for iteration in range(max_iterations):
            # Think phase
            reasoning = self.think(task, context)

            iteration_data = {
                "iteration": iteration + 1,
                "reasoning": reasoning,
                "actions": []
            }

            # Act phase - execute selected tools
            if reasoning["selected_tools"]:
                for tool_name in reasoning["selected_tools"]:
                    action_result = self.act(tool_name, context)
                    iteration_data["actions"].append({
                        "tool": tool_name,
                        "result": action_result
                    })
            else:
                # No tools needed, task might be complete
                logger.info("No tools selected, completing task")
                results["status"] = "completed"
                results["final_result"] = "Task analyzed, no actions needed"
                break

            results["iterations"].append(iteration_data)

            # Simple completion check
            if self._is_task_complete(iteration_data):
                results["status"] = "completed"
                results["final_result"] = iteration_data["actions"][-1]["result"]
                break

        if results["status"] == "running":
            results["status"] = "max_iterations_reached"

        logger.info(f"Agent completed task with status: {results['status']}")
        return results

    def _is_task_complete(self, iteration_data: Dict) -> bool:
        """Check if the task is complete based on iteration results"""
        # Simple completion logic - in real implementation,
        # this would involve LLM judgment
        actions = iteration_data.get("actions", [])
        if not actions:
            return False

        # Check if any action returned an error
        for action in actions:
            if isinstance(action["result"], dict) and "error" in action["result"]:
                return False

        return True

    def get_memory(self) -> List[Dict]:
        """Retrieve agent's memory"""
        return self.memory

    def clear_memory(self):
        """Clear agent's memory"""
        self.memory = []
        logger.info("Agent memory cleared")

    def export_state(self) -> Dict[str, Any]:
        """Export agent state for persistence"""
        return {
            "name": self.name,
            "system_prompt": self.system_prompt,
            "tools": [{"name": t["name"], "description": t["description"]} for t in self.tools],
            "memory": self.memory,
            "timestamp": datetime.now().isoformat()
        }


if __name__ == "__main__":
    # Example usage
    def example_tool(params):
        return f"Executed with params: {params}"

    agent = Agent(
        name="DemoAgent",
        system_prompt="You are a helpful AI agent that can use tools to accomplish tasks."
    )

    agent.register_tool(
        name="search",
        function=example_tool,
        description="Search for information"
    )

    result = agent.run("Search for information about AI")
    print(json.dumps(result, indent=2))
