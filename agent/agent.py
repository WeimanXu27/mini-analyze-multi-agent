from langgraph.graph import StateGraph, START, END
from agent.utils.state import MiniAnalyzeState
from agent.utils.nodes import (
    business_understanding,
    data_understanding,
    data_preparation,
    modeling,
    evaluation,
    report_generation,
)


def create_agent() -> StateGraph:
    """
    Create and configure the Mini-Analyze agent graph.
    
    Workflow:
    START → business_understanding → data_understanding → data_preparation 
    → modeling → evaluation → report_generation → END
    """
    workflow = StateGraph(MiniAnalyzeState)
    
    # Add all nodes
    workflow.add_node("business_understanding", business_understanding)
    workflow.add_node("data_understanding", data_understanding)
    workflow.add_node("data_preparation", data_preparation)
    workflow.add_node("modeling", modeling)
    workflow.add_node("evaluation", evaluation)
    workflow.add_node("report_generation", report_generation)
    
    # Set entry point
    workflow.add_edge(START, "business_understanding")
    
    # Nodes handle their own routing via Command, so we just need END edge
    # The final node (report_generation) routes to END via Command
    
    return workflow.compile()


# Export the agent graph
agent = create_agent()
