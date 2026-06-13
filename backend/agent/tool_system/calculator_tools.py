import ast
import operator as op


_ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.Mod: op.mod,
}


def _eval(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed")

    if isinstance(node, ast.BinOp):
        operator = _ALLOWED_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError("Unsupported operator")
        return operator(_eval(node.left), _eval(node.right))

    if isinstance(node, ast.UnaryOp):
        operator = _ALLOWED_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError("Unsupported unary operator")
        return operator(_eval(node.operand))

    raise ValueError("Invalid expression")


def calculator(expression: str) -> dict:
    tree = ast.parse(expression, mode="eval")
    result = _eval(tree.body)

    return {
        "expression": expression,
        "result": result,
    }