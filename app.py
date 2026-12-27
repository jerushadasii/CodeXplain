
import ast
import operator
import re
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


# =========================================================
# SAFE PYTHON TRACER - DOES NOT USE exec() OR eval()
# =========================================================

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow
}

CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge
}


class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


class UserFunction:
    def __init__(self, node):
        self.node = node


class SafeTracer:

    def __init__(self):
        self.env = {}
        self.functions = {}
        self.output = []
        self.steps = []
        self.max_steps = 150
        self.max_loop = 100
        self.depth = 0

    def record(self, message):
        if len(self.steps) >= self.max_steps:
            return

        variables = {}

        for key, value in self.env.items():
            if not key.startswith("__") and not isinstance(value, UserFunction):
                variables[key] = repr(value)[:100]

        self.steps.append({
            "message": message,
            "variables": variables
        })

    def evaluate(self, node):

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            raise ValueError("Unknown variable: " + node.id)

        if isinstance(node, ast.List):
            return [self.evaluate(x) for x in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self.evaluate(x) for x in node.elts)

        if isinstance(node, ast.Dict):
            return {
                self.evaluate(k): self.evaluate(v)
                for k, v in zip(node.keys, node.values)
            }

        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))

            if not op:
                raise ValueError("Unsupported mathematical operation.")

            left = self.evaluate(node.left)
            right = self.evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Large powers are not supported.")

            return op(left, right)

        if isinstance(node, ast.UnaryOp):
            value = self.evaluate(node.operand)

            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return +value
            if isinstance(node.op, ast.Not):
                return not value

            raise ValueError("Unsupported unary operation.")

        if isinstance(node, ast.Compare):
            left = self.evaluate(node.left)

            for op_node, comparator in zip(node.ops, node.comparators):
                right = self.evaluate(comparator)
                op = CMP_OPS.get(type(op_node))

                if not op or not op(left, right):
                    return False

                left = right

            return True

        if isinstance(node, ast.BoolOp):
            values = [self.evaluate(x) for x in node.values]

            if isinstance(node.op, ast.And):
                return all(values)

            if isinstance(node.op, ast.Or):
                return any(values)

        if isinstance(node, ast.Subscript):
            value = self.evaluate(node.value)
            index = self.evaluate(node.slice)
            return value[index]

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only simple function calls are supported.")

            name = node.func.id
            args = [self.evaluate(x) for x in node.args]

            builtins = {
                "range": range,
                "len": len,
                "int": int,
                "float": float,
                "str": str,
                "abs": abs,
                "min": min,
                "max": max,
                "sum": sum
            }

            if name == "print":
                text = " ".join(str(x) for x in args)
                self.output.append(text)
                return None

            if name in builtins:
                result = builtins[name](*args)

                if isinstance(result, range):
                    if len(result) > self.max_loop:
                        raise ValueError("Range exceeds the safe limit.")
                    return list(result)

                return result

            if name in self.functions:
                return self.call_function(name, args)

            raise ValueError("Unsupported function: " + name)

        raise ValueError(
            "This expression is not supported by the safe tracer."
        )

    def assign(self, target, value):

        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return

        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)):
                raise ValueError("Multiple assignment needs multiple values.")

            if len(target.elts) != len(value):
                raise ValueError("Number of assigned values does not match.")

            for item, val in zip(target.elts, value):
                self.assign(item, val)
            return

        raise ValueError("This assignment type is not supported.")

    def execute_block(self, statements):

        for node in statements:

            if len(self.steps) >= self.max_steps:
                raise ValueError("Step limit reached.")

            if isinstance(node, ast.FunctionDef):
                self.functions[node.name] = UserFunction(node)
                self.record("Defined function: " + node.name)

            elif isinstance(node, ast.Assign):
                value = self.evaluate(node.value)

                for target in node.targets:
                    self.assign(target, value)

                self.record("Assigned a new value.")

            elif isinstance(node, ast.AnnAssign):
                if node.value:
                    self.assign(node.target, self.evaluate(node.value))
                    self.record("Assigned a variable.")

            elif isinstance(node, ast.AugAssign):
                op = BIN_OPS.get(type(node.op))

                if not op or not isinstance(node.target, ast.Name):
                    raise ValueError("Unsupported update operation.")

                old = self.env[node.target.id]
                new = op(old, self.evaluate(node.value))
                self.env[node.target.id] = new

                self.record("Updated variable: " + node.target.id)

            elif isinstance(node, ast.Expr):
                self.evaluate(node.value)

                if not (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "print"
                ):
                    self.record("Evaluated an expression.")

            elif isinstance(node, ast.If):
                condition = self.evaluate(node.test)

                self.record(
                    "Condition evaluated to " + str(condition)
                )

                if condition:
                    self.execute_block(node.body)
                else:
                    self.execute_block(node.orelse)

            elif isinstance(node, ast.For):

                if not isinstance(node.target, ast.Name):
                    raise ValueError("Only simple loop variables are supported.")

                values = self.evaluate(node.iter)

                if not isinstance(values, (list, tuple, str)):
                    raise ValueError("Unsupported loop sequence.")

                if len(values) > self.max_loop:
                    raise ValueError("Loop exceeds the safe limit.")

                for value in values:
                    self.env[node.target.id] = value
                    self.record("Loop iteration: " + str(value))
                    self.execute_block(node.body)

                if node.orelse:
                    self.execute_block(node.orelse)

            elif isinstance(node, ast.While):

                count = 0

                while self.evaluate(node.test):
                    count += 1

                    if count > self.max_loop:
                        raise ValueError("Loop safety limit reached.")

                    self.record("While loop iteration " + str(count))
                    self.execute_block(node.body)

                if node.orelse:
                    self.execute_block(node.orelse)

            elif isinstance(node, ast.Return):
                value = self.evaluate(node.value) if node.value else None
                raise ReturnSignal(value)

            elif isinstance(node, ast.Pass):
                self.record("Skipped an empty instruction.")

            else:
                raise ValueError(
                    "Unsupported statement: " + type(node).__name__
                )

    def call_function(self, name, args):

        if self.depth >= 10:
            raise ValueError("Maximum function call depth reached.")

        function = self.functions[name]
        node = function.node

        parameters = node.args.args

        if len(args) != len(parameters):
            raise ValueError(
                "Function " + name + " received an unexpected number of arguments."
            )

        old_env = self.env.copy()
        self.depth += 1

        try:
            self.env.update({
                param.arg: value
                for param, value in zip(parameters, args)
            })

            try:
                self.execute_block(node.body)
            except ReturnSignal as result:
                return result.value

            return None

        finally:
            self.env = old_env
            self.depth -= 1

    def run(self, code):

        try:
            tree = ast.parse(code)
            self.execute_block(tree.body)

            return {
                "success": True,
                "output": self.output,
                "steps": self.steps,
                "message": "Analysis completed."
            }

        except Exception as error:

            return {
                "success": False,
                "output": self.output,
                "steps": self.steps,
                "message": str(error)
            }


# =========================================================
# LANGUAGE DETECTION
# =========================================================

def detect_language(code, selected):

    if selected != "auto":
        return selected

    low = code.lower()

    if "<html" in low or "<!doctype html" in low:
        return "HTML"

    if re.search(r"\bselect\b.*\bfrom\b", low, re.I | re.S):
        return "SQL"

    if "console.log" in code or "=>" in code:
        return "JavaScript"

    if "#include" in code and ("cout" in code or "std::" in code):
        return "C++"

    if "#include" in code:
        return "C"

    if "public static void main" in code:
        return "Java"

    if re.search(r"\b(def|elif|print)\b", code):
        return "Python"

    if re.search(r"\b(color|margin|padding|display)\s*:", low):
        return "CSS"

    return "Code"


# =========================================================
# LINE EXPLANATION
# =========================================================

def explain_line(line, language="Code"):

    s = line.strip()

    if not s:
        return "Blank line used to improve readability."

    if s.startswith(("#", "//", "--", "/*", "*")):
        return "Comment: provides information to the programmer."

    if re.match(r"(import|from)\s+", s):
        return "Imports a module or specific functionality."

    if re.match(r"#include\b", s):
        return "Includes a library header file."

    if re.match(r"(def|function)\s+", s):
        return "Defines a reusable function."

    if re.match(r"class\s+", s):
        return "Defines a class to organise related data and methods."

    if re.match(r"(if|elif|else|switch|case)\b", s):
        return "Controls decisions by checking a condition."

    if re.match(r"(for|while)\b", s):
        return "Starts a loop that repeats instructions."

    if re.match(r"return\b", s):
        return "Returns a result from the current function."

    if re.match(
        r"[a-zA-Z_]\w*\s*,\s*[a-zA-Z_]\w*\s*=",
        s
    ):
        if "+" in s:
            return (
                "Updates multiple variables simultaneously. "
                "Python evaluates the right-hand expressions first "
                "before assigning the new values. This pattern is "
                "commonly used in Fibonacci sequences."
            )

        return "Assigns multiple values to multiple variables."

    if re.search(r"\.append\s*\(", s):
        return "Adds an item to the end of a list."

    if re.search(r"\+\+", s):
        return "Increases a variable by one."

    if re.search(r"\+=", s):
        return "Adds a value to the existing variable."

    if re.search(r"-=", s):
        return "Subtracts a value from the existing variable."

    if re.match(r"(print|console\.log|System\.out\.print|cout)", s):
        return "Displays information or program output."

    if re.match(r"(input|prompt|scanf|cin)\b", s):
        return "Accepts input from the user."

    if re.match(r"(try|catch|except|finally|raise|throw)\b", s):
        return "Handles errors or unexpected situations."

    if re.match(r"(SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b", s, re.I):
        descriptions = {
            "SELECT": "Retrieves data from a database.",
            "INSERT": "Adds new records to a database.",
            "UPDATE": "Modifies existing database records.",
            "DELETE": "Removes records from a database.",
            "CREATE": "Creates a database object.",
            "ALTER": "Changes the structure of a database object.",
            "DROP": "Removes a database object."
        }

        command = s.split()[0].upper()
        return descriptions.get(command, "Performs a SQL operation.")

    if re.match(r"(const|let|var)\s+", s):
        return "Declares a JavaScript variable."

    if re.match(r"[a-zA-Z_]\w*\s*=", s):
        return "Creates or updates a variable by assigning a value."

    if language == "HTML" or re.match(r"</?[a-zA-Z][^>]*>", s):

        if s.startswith("</"):
            return "Closes an HTML element."

        if s.startswith("<!"):
            return "Declares the document type."

        return "Defines an HTML element used to structure a webpage."

    if language == "CSS":
        return "Defines styling rules for webpage appearance."

    if "(" in s and ")" in s:
        return "Calls a function or method."

    if s.endswith(":"):
        return "Introduces a block of related instructions."

    return "This statement contributes to the program's logic."


def generate_concepts(code):

    patterns = [
        (r"\b(def|function)\b", "Functions: reusable blocks of code."),
        (r"\b(for|while)\b", "Loops: repeat instructions."),
        (r"\b(if|elif|else|switch)\b", "Conditions: control decision-making."),
        (r"\b(input|prompt|scanf|cin)\b", "Input: accepts user information."),
        (r"\b(print|console\.log|cout)\b", "Output: displays information."),
        (r"\bclass\b", "Classes: organise related data and behaviour."),
        (r"\b(SELECT|INSERT|UPDATE|DELETE)\b", "SQL: works with database information."),
        (r"\b(import|from|#include)\b", "Imports: make libraries available."),
        (r"\breturn\b", "Return: sends a result from a function."),
        (r"\.append\s*\(", "Lists: store collections of items.")
    ]

    concepts = []

    for pattern, description in patterns:
        if re.search(pattern, code, re.I):
            concepts.append(description)

    if not concepts:
        concepts = [
            "Statements: instructions that make up the program.",
            "Variables: store information used by the program.",
            "Program flow: determines the order of execution."
        ]

    return concepts


def generate_explanation(code, language):

    lines = code.splitlines()
    concepts = generate_concepts(code)

    overview = (
        f"This is a {language} program containing {len(lines)} lines. "
        "It contains instructions that work together to perform a task. "
        "The explanation is generated using built-in rules and does "
        "not execute the submitted program."
    )

    results = [
        {
            "code": line,
            "explanation": explain_line(line, language)
        }
        for line in lines[:500]
    ]

    notes = (
        f"Language: {language}\n"
        f"Total lines: {len(lines)}\n\n"
        "KEY CONCEPTS:\n"
        + "\n".join("- " + item for item in concepts)
        + "\n\nSTUDY TIPS:\n"
        "- Read the code from top to bottom.\n"
        "- Identify variables and their values.\n"
        "- Understand conditions and loops.\n"
        "- Follow function calls and return values.\n"
        "- Try simple examples to understand the logic.\n\n"
        "Note: Complex code may require additional manual analysis."
    )

    return {
        "language": language,
        "overview": overview,
        "concepts": concepts,
        "lines": results,
        "notes": notes
    }


# =========================================================
# FRONTEND
# =========================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CodeXplain 2.0</title>

<link rel="stylesheet"
 href="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/codemirror.min.css">

<link rel="stylesheet"
 href="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/theme/material-darker.min.css">

<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/codemirror.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/python/python.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/javascript/javascript.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/clike/clike.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/sql/sql.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/xml/xml.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/css/css.min.js"></script>

<script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>

<style>

:root{
 --bg:#080e1b;
 --sidebar:#0d1728;
 --panel:#111d30;
 --panel2:#0b1525;
 --border:#293b56;
 --text:#edf3ff;
 --muted:#9cacc5;
 --blue:#65b5ff;
 --accent:#559cff;
 --green:#68dca6;
}

body.light{
 --bg:#eef3fa;
 --sidebar:#ffffff;
 --panel:#ffffff;
 --panel2:#f5f8fc;
 --border:#d7e0ed;
 --text:#17263d;
 --muted:#64748b;
 --blue:#1767bd;
 --accent:#2679d9;
 --green:#16875b;
}

*{box-sizing:border-box}

body{
 margin:0;
 background:var(--bg);
 color:var(--text);
 font-family:Segoe UI,Arial,sans-serif;
 transition:.2s;
}

button,input,select{font:inherit}

button{
 cursor:pointer;
 border:0;
 border-radius:8px;
 padding:10px 14px;
 font-weight:600;
}

.primary{
 background:var(--accent);
 color:white;
}

.secondary{
 background:var(--panel2);
 color:var(--text);
 border:1px solid var(--border);
}

button:hover{filter:brightness(1.12)}
button:disabled{opacity:.5;cursor:wait}

.layout{
 display:flex;
 min-height:100vh;
}

.sidebar{
 width:235px;
 flex-shrink:0;
 background:var(--sidebar);
 border-right:1px solid var(--border);
 padding:24px 15px;
 display:flex;
 flex-direction:column;
}

.logo{
 font-size:22px;
 font-weight:800;
 color:var(--blue);
 padding:5px 12px 30px;
}

.nav-label{
 color:var(--muted);
 font-size:10px;
 letter-spacing:1.5px;
 padding:12px;
}

.nav{
 width:100%;
 text-align:left;
 background:transparent;
 color:var(--muted);
 margin:3px 0;
 padding:12px;
 border-radius:9px;
}

.nav.active,.nav:hover{
 background:var(--panel2);
 color:var(--blue);
}

.sidebar-bottom{
 margin-top:auto;
 border-top:1px solid var(--border);
 padding-top:15px;
}

.main{
 flex:1;
 min-width:0;
 padding:28px;
}

.topbar{
 display:flex;
 justify-content:space-between;
 align-items:center;
 gap:15px;
 margin-bottom:28px;
}

.topbar h2{margin:0;font-size:20px}

.top-actions{
 display:flex;
 gap:9px;
 align-items:center;
}

.page{display:none}
.page.active{display:block}

.welcome{
 background:linear-gradient(120deg,#16355a,#172746,#25214d);
 border-radius:17px;
 padding:27px;
 margin-bottom:23px;
 color:#f3f7ff;
}

.welcome h1{
 margin:0 0 8px;
 font-size:27px;
}

.welcome p{
 color:#c4d6ef;
 margin:0;
 line-height:1.6;
}

.stats{
 display:grid;
 grid-template-columns:repeat(3,minmax(0,1fr));
 gap:15px;
 margin-bottom:23px;
}

.stat,.panel,.feature-card{
 background:var(--panel);
 border:1px solid var(--border);
 border-radius:13px;
 padding:19px;
}

.stat small{color:var(--muted)}
.stat strong{
 display:block;
 font-size:25px;
 margin-top:9px;
}

.section-title{
 font-size:16px;
 margin:22px 0 13px;
}

.feature-grid{
 display:grid;
 grid-template-columns:repeat(3,minmax(0,1fr));
 gap:14px;
}

.feature-card{
 cursor:pointer;
 transition:.2s;
}

.feature-card:hover{
 border-color:var(--accent);
 transform:translateY(-2px);
}

.feature-card .symbol{
 font-size:23px;
 margin-bottom:12px;
}

.feature-card strong{display:block}
.feature-card p{
 color:var(--muted);
 font-size:12px;
 line-height:1.6;
}

.workspace{
 display:grid;
 grid-template-columns:minmax(0,1fr) minmax(0,1fr);
 gap:17px;
}

.panel h3{
 margin:0 0 15px;
 font-size:15px;
}

.toolbar{
 display:flex;
 gap:8px;
 flex-wrap:wrap;
 margin-bottom:13px;
}

select{
 background:var(--panel2);
 color:var(--text);
 border:1px solid var(--border);
 padding:10px;
 border-radius:8px;
}

.editor-wrap{
 border:1px solid var(--border);
 border-radius:10px;
 overflow:hidden;
}

.CodeMirror{
 height:380px;
 font-size:13px;
 line-height:1.6;
 background:#0b1525;
 color:#e5efff;
}

.CodeMirror-gutters{
 background:#101c2e;
 border-right:1px solid #293b56;
}

.output{
 background:var(--panel2);
 border:1px solid var(--border);
 border-radius:10px;
 min-height:380px;
 max-height:600px;
 overflow:auto;
 padding:17px;
}

.output h4{
 color:var(--blue);
 margin:18px 0 8px;
}

.output p,.output li{
 color:var(--muted);
 font-size:13px;
 line-height:1.8;
}

.result-line{
 padding:10px 0;
 border-bottom:1px solid var(--border);
}

.result-line code{
 display:block;
 color:var(--blue);
 white-space:pre-wrap;
 overflow-wrap:anywhere;
 font-size:12px;
}

.result-line p{margin:7px 0 0}

.mini-actions{
 display:flex;
 gap:8px;
 flex-wrap:wrap;
 margin-top:13px;
}

.tabs{
 display:flex;
 gap:8px;
 flex-wrap:wrap;
 margin-bottom:15px;
}

.tab{
 background:var(--panel2);
 color:var(--muted);
 border:1px solid var(--border);
}

.tab.active{
 color:var(--blue);
 border-color:var(--accent);
}

.tool-panel{
 display:none;
}

.tool-panel.active{display:block}

.step-card{
 border:1px solid var(--border);
 background:var(--panel2);
 padding:14px;
 border-radius:9px;
 margin-bottom:10px;
}

.step-card strong{color:var(--blue)}

.variable-list{
 display:flex;
 flex-wrap:wrap;
 gap:7px;
 margin-top:9px;
}

.variable{
 background:var(--panel);
 border:1px solid var(--border);
 border-radius:6px;
 padding:5px 9px;
 font-size:12px;
}

.flowbox{
 background:var(--panel2);
 border:1px solid var(--border);
 border-radius:10px;
 padding:15px;
 overflow:auto;
 min-height:250px;
}

.quiz-option{
 display:block;
 width:100%;
 text-align:left;
 background:var(--panel2);
 border:1px solid var(--border);
 color:var(--text);
 margin:8px 0;
}

.quiz-option.selected{border-color:var(--accent)}
.quiz-option.correct{border-color:#20a66b}
.quiz-option.wrong{border-color:#df6464}

.history-item{
 padding:14px;
 border:1px solid var(--border);
 background:var(--panel2);
 border-radius:9px;
 margin-bottom:10px;
 display:flex;
 justify-content:space-between;
 gap:10px;
 align-items:center;
}

.history-item small{color:var(--muted)}

.empty{
 color:var(--muted);
 text-align:center;
 padding:35px 10px;
}

.note-text{
 white-space:pre-wrap;
 font-size:13px;
 line-height:1.8;
 color:var(--muted);
}

footer{
 color:var(--muted);
 text-align:center;
 font-size:11px;
 padding:30px 0 10px;
}

@media(max-width:950px){
 .sidebar{width:190px}
 .workspace{grid-template-columns:1fr}
 .feature-grid{grid-template-columns:repeat(2,1fr)}
}

@media(max-width:650px){
 .layout{display:block}
 .sidebar{
  width:100%;
  padding:12px;
  border-right:0;
  border-bottom:1px solid var(--border);
 }
 .logo{padding:8px}
 .nav-label,.sidebar-bottom{display:none}
 .sidebar nav{
  display:flex;
  flex-wrap:wrap;
 }
 .nav{
  width:auto;
  font-size:11px;
  padding:9px;
 }
 .main{padding:15px}
 .stats{grid-template-columns:1fr}
 .feature-grid{grid-template-columns:1fr}
 .topbar{align-items:flex-start}
 .welcome h1{font-size:22px}
}

</style>
</head>

<body>

<div class="layout">

<aside class="sidebar">

 <div class="logo">&lt;/&gt; CodeXplain</div>

 <div class="nav-label">WORKSPACE</div>

 <nav>
  <button class="nav active" data-page="dashboard">⌂ Dashboard</button>
  <button class="nav" data-page="explainer">⌘ Code Explainer</button>
  <button class="nav" data-page="tools">◇ Learning Tools</button>
  <button class="nav" data-page="history">◷ Recent History</button>
 </nav>

 <div class="sidebar-bottom">
  <button class="nav" onclick="toggleTheme()">◐ Change Theme</button>
  <button class="nav" data-page="about">ⓘ About CodeXplain</button>
 </div>

</aside>


<main class="main">

 <div class="topbar">
  <h2 id="pageTitle">Dashboard</h2>
  <div class="top-actions">
   <button class="secondary" onclick="toggleTheme()">◐ Theme</button>
  </div>
 </div>


<!-- DASHBOARD -->

<section class="page active" id="dashboard">

 <div class="welcome">
  <h1>Welcome to CodeXplain 2.0 👋</h1>
  <p>
   Understand code, explore programming logic and improve your
   coding knowledge through interactive learning tools.
  </p>
 </div>

 <div class="stats">

  <div class="stat">
   <small>Supported Languages</small>
   <strong>8+</strong>
  </div>

  <div class="stat">
   <small>Learning Tools</small>
   <strong>5+</strong>
  </div>

  <div class="stat">
   <small>Saved History Items</small>
   <strong id="historyCount">0</strong>
  </div>

 </div>

 <h3 class="section-title">Explore Workspace</h3>

 <div class="feature-grid">

  <div class="feature-card" onclick="showPage('explainer')">
   <div class="symbol">⌘</div>
   <strong>Code Explainer</strong>
   <p>Understand code with simple line-by-line explanations.</p>
  </div>

  <div class="feature-card" onclick="showTool('trace')">
   <div class="symbol">↳</div>
   <strong>Step-by-Step Tracer</strong>
   <p>Follow variables and program execution steps.</p>
  </div>

  <div class="feature-card" onclick="showTool('flow')">
   <div class="symbol">◇</div>
   <strong>Flowchart Generator</strong>
   <p>Visualise program logic through flowcharts.</p>
  </div>

  <div class="feature-card" onclick="showTool('output')">
   <div class="symbol">▶</div>
   <strong>Output Prediction</strong>
   <p>Explore the output of supported Python programs.</p>
  </div>

  <div class="feature-card" onclick="showTool('quiz')">
   <div class="symbol">?</div>
   <strong>Interactive Quiz</strong>
   <p>Test your understanding of programming concepts.</p>
  </div>

  <div class="feature-card" onclick="showPage('history')">
   <div class="symbol">◷</div>
   <strong>Recent History</strong>
   <p>Revisit previously explained code snippets.</p>
  </div>

 </div>

</section>


<!-- EXPLAINER -->

<section class="page" id="explainer">

 <div class="workspace">

  <div class="panel">

   <h3>Code Editor</h3>

   <div class="toolbar">

    <select id="language" onchange="changeEditorMode()">
     <option value="auto">Auto Detect</option>
     <option value="Python">Python</option>
     <option value="JavaScript">JavaScript</option>
     <option value="Java">Java</option>
     <option value="C">C</option>
     <option value="C++">C++</option>
     <option value="SQL">SQL</option>
     <option value="HTML">HTML</option>
     <option value="CSS">CSS</option>
    </select>

    <label class="secondary" style="padding:10px;border-radius:8px;cursor:pointer">
     Upload
     <input type="file" id="file" hidden
      accept=".py,.js,.java,.c,.cpp,.sql,.html,.css,.txt">
    </label>

   </div>

   <div class="editor-wrap">
    <textarea id="code"></textarea>
   </div>

   <div class="mini-actions">
    <button class="primary" id="explainButton" onclick="explainCode()">
     Explain Code
    </button>

    <button class="secondary" onclick="clearCode()">Clear</button>
   </div>

   <p style="font-size:11px;color:var(--muted);line-height:1.6">
    Syntax highlighting and line numbers are provided by the editor.
    Upload limit: 2 MB.
   </p>

  </div>


  <div class="panel">

   <h3>Explanation & Study Notes</h3>

   <div class="output" id="result">
    <div class="empty">
     <h3>Welcome to CodeXplain</h3>
     <p>Your explanation will appear here.</p>
    </div>
   </div>

   <div class="mini-actions">
    <button class="primary" onclick="downloadPDF()">Download PDF</button>
    <button class="secondary" onclick="copyNotes()">Copy Notes</button>
   </div>

  </div>

 </div>

</section>


<!-- LEARNING TOOLS -->

<section class="page" id="tools">

 <div class="panel">

  <h3>Interactive Learning Workspace</h3>

  <div class="tabs">

   <button class="tab active" data-tool="trace">Step Tracer</button>
   <button class="tab" data-tool="flow">Flowchart</button>
   <button class="tab" data-tool="output">Output</button>
   <button class="tab" data-tool="quiz">Quiz</button>

  </div>


  <div class="tool-panel active" id="trace">

   <h3>Step-by-Step Code Tracer</h3>

   <p style="color:var(--muted);font-size:13px">
    Trace supported Python statements and inspect variable changes.
   </p>

   <button class="primary" onclick="runAnalysis()">Start Tracing</button>

   <div id="traceResult" style="margin-top:18px">
    <div class="empty">Run an analysis to see execution steps.</div>
   </div>

  </div>


  <div class="tool-panel" id="flow">

   <h3>Visual Flowchart Generator</h3>

   <p style="color:var(--muted);font-size:13px">
    Create a basic flowchart from your code structure.
   </p>

   <button class="primary" onclick="generateFlow()">Generate Flowchart</button>

   <div class="flowbox" id="flowResult" style="margin-top:18px">
    <div class="empty">Your flowchart will appear here.</div>
   </div>

  </div>


  <div class="tool-panel" id="output">

   <h3>Output Prediction</h3>

   <p style="color:var(--muted);font-size:13px">
    Predict output for a limited, safe subset of Python.
   </p>

   <button class="primary" onclick="runAnalysis()">Analyse Output</button>

   <div class="output" id="outputResult" style="margin-top:18px">
    <div class="empty">Your predicted output will appear here.</div>
   </div>

  </div>


  <div class="tool-panel" id="quiz">

   <h3>Programming Knowledge Quiz</h3>

   <p style="color:var(--muted);font-size:13px">
    Test your knowledge of programming fundamentals.
   </p>

   <button class="primary" onclick="startQuiz()">Start Quiz</button>

   <div id="quizResult" style="margin-top:18px">
    <div class="empty">Start a quiz to test your knowledge.</div>
   </div>

  </div>

 </div>

</section>


<!-- HISTORY -->

<section class="page" id="history">

 <div class="panel">

  <h3>Recent Code History</h3>

  <p style="color:var(--muted);font-size:13px">
   Your recently explained code is saved in this browser.
  </p>

  <button class="secondary" onclick="clearHistory()">Clear History</button>

  <div id="historyList" style="margin-top:17px"></div>

 </div>

</section>


<!-- ABOUT -->

<section class="page" id="about">

 <div class="panel">

  <h3>About CodeXplain 2.0</h3>

  <p style="color:var(--muted);line-height:1.9;font-size:14px">
   CodeXplain is a programming learning platform designed to help
   beginners understand code through simple explanations and
   interactive learning tools.
  </p>

  <h3>Technology Stack</h3>

  <ul style="color:var(--muted);line-height:2">
   <li>Python</li>
   <li>Flask</li>
   <li>HTML, CSS and JavaScript</li>
   <li>CodeMirror Editor</li>
   <li>Mermaid Flowcharts</li>
   <li>jsPDF Study Notes</li>
  </ul>

  <h3>Important Information</h3>

  <p style="color:var(--muted);line-height:1.8;font-size:13px">
   Code explanations use rule-based logic. The Python tracer
   uses a restricted interpreter and does not execute arbitrary
   submitted Python code. Other programming languages are
   explained but are not simulated.
  </p>

 </div>

</section>


<footer>
 CodeXplain 2.0 | Learn • Understand • Practice
</footer>

</main>

</div>


<script>

mermaid.initialize({
 startOnLoad:false,
 theme:"dark",
 securityLevel:"strict"
});


let editor;
let latestExplanation = null;
let latestAnalysis = null;
let currentQuiz = [];
let quizAnswers = {};


const samples = {
 Python:
`def fibonacci(n):
    a, b = 0, 1
    for i in range(n):
        print(a)
        a, b = b, a + b

fibonacci(10)`,
 JavaScript:
`function greet(name) {
    console.log("Hello " + name);
}
greet("World");`,
 Java:
`public class Main {
    public static void main(String[] args) {
        int a = 10;
        int b = 20;
        System.out.println(a + b);
    }
}`,
 C:
`#include <stdio.h>
int main() {
    int a = 10;
    int b = 20;
    printf("%d", a + b);
    return 0;
}`,
 "C++":
`#include <iostream>
using namespace std;
int main() {
    int a = 10;
    int b = 20;
    cout << a + b;
    return 0;
}`,
 SQL:
`SELECT name, marks
FROM students
WHERE marks > 80;`,
 HTML:
`<!DOCTYPE html>
<html>
<head>
<title>My Page</title>
</head>
<body>
<h1>Hello World</h1>
</body>
</html>`,
 CSS:
`body {
    background-color: #080e1b;
    color: white;
    margin: 20px;
}`
};


window.addEventListener("load",()=>{

 editor = CodeMirror.fromTextArea(
  document.getElementById("code"),
  {
   lineNumbers:true,
   mode:"python",
   theme:"material-darker",
   indentUnit:4,
   lineWrapping:true,
   tabSize:4
  }
 );

 editor.setValue(samples.Python);

 updateHistoryCount();
 renderHistory();

 document.querySelectorAll("[data-page]").forEach(button=>{
  button.addEventListener("click",()=>{
   showPage(button.dataset.page);
  });
 });

 document.querySelectorAll("[data-tool]").forEach(button=>{
  button.addEventListener("click",()=>{
   showTool(button.dataset.tool);
  });
 });

 document.getElementById("file").addEventListener("change",uploadFile);

});


function getCode(){
 return editor ? editor.getValue() : "";
}


function showPage(name){

 document.querySelectorAll(".page").forEach(p=>{
  p.classList.remove("active");
 });

 document.querySelectorAll(".nav[data-page]").forEach(b=>{
  b.classList.remove("active");
 });

 const page = document.getElementById(name);

 if(page) page.classList.add("active");

 const nav = document.querySelector('.nav[data-page="'+name+'"]');

 if(nav) nav.classList.add("active");

 const titles = {
  dashboard:"Dashboard",
  explainer:"Code Explainer",
  tools:"Learning Tools",
  history:"Recent History",
  about:"About CodeXplain"
 };

 document.getElementById("pageTitle").textContent =
  titles[name] || "CodeXplain";

}


function showTool(name){

 showPage("tools");

 document.querySelectorAll(".tool-panel").forEach(p=>{
  p.classList.remove("active");
 });

 document.querySelectorAll("[data-tool]").forEach(b=>{
  b.classList.remove("active");
 });

 const panel = document.getElementById(name);

 if(panel) panel.classList.add("active");

 const tab = document.querySelector('[data-tool="'+name+'"]');

 if(tab) tab.classList.add("active");

}


function changeEditorMode(){

 const lang = document.getElementById("language").value;

 const modes = {
  Python:"python",
  JavaScript:"javascript",
  Java:"text/x-java",
  C:"text/x-csrc",
  "C++":"text/x-c++src",
  SQL:"text/x-sql",
  HTML:"xml",
  CSS:"css"
 };

 editor.setOption("mode",modes[lang] || "python");

}


function detectLanguage(code){

 if(/<html|<!doctype html/i.test(code)) return "HTML";
 if(/\bselect\b[\s\S]*\bfrom\b/i.test(code)) return "SQL";
 if(/console\.log|=>/.test(code)) return "JavaScript";
 if(/#include/.test(code) && /cout|std::/.test(code)) return "C++";
 if(/#include/.test(code)) return "C";
 if(/public static void main/.test(code)) return "Java";
 if(/\b(def|elif|print)\b/.test(code)) return "Python";
 if(/\b(color|margin|padding|display)\s*:/i.test(code)) return "CSS";

 return "Python";

}


async function uploadFile(event){

 const file = event.target.files[0];

 if(!file) return;

 if(file.size > 2*1024*1024){
  alert("Maximum file size is 2 MB.");
  event.target.value="";
  return;
 }

 const code = await file.text();

 editor.setValue(code);

 const ext = file.name.split(".").pop().toLowerCase();

 const map = {
  py:"Python",
  js:"JavaScript",
  java:"Java",
  c:"C",
  cpp:"C++",
  sql:"SQL",
  html:"HTML",
  css:"CSS"
 };

 if(map[ext]){
  document.getElementById("language").value=map[ext];
  changeEditorMode();
 }

}


async function postJSON(url,payload){

 const response = await fetch(url,{
  method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify(payload)
 });

 const data = await response.json();

 if(!response.ok){
  throw new Error(data.error || "Request failed.");
 }

 return data;

}


function escapeHTML(value){

 return String(value).replace(/[&<>"']/g,c=>({
  "&":"&amp;",
  "<":"&lt;",
  ">":"&gt;",
  '"':"&quot;",
  "'":"&#39;"
 }[c]));

}


async function explainCode(){

 const code = getCode();

 if(!code.trim()){
  alert("Please enter code first.");
  return;
 }

 const button = document.getElementById("explainButton");

 button.disabled=true;
 button.textContent="Explaining...";

 const result = document.getElementById("result");

 result.innerHTML="<p>Generating explanation...</p>";

 try{

  const language = document.getElementById("language").value;

  const data = await postJSON("/api/explain",{
   code:code,
   language:language
  });

  latestExplanation = data;

  renderExplanation(data);

  saveHistory(code,data.language);

 }catch(error){

  result.innerHTML="<p>"+escapeHTML(error.message)+"</p>";

 }finally{

  button.disabled=false;
  button.textContent="Explain Code";

 }

}


function renderExplanation(data){

 const result=document.getElementById("result");

 let html="<h4>Program Overview</h4>";
 html+="<p>"+escapeHTML(data.overview)+"</p>";

 html+="<h4>Key Concepts</h4><ul>";

 data.concepts.forEach(item=>{
  html+="<li>"+escapeHTML(item)+"</li>";
 });

 html+="</ul><h4>Line-by-Line Explanation</h4>";

 data.lines.forEach((item,index)=>{

  html+='<div class="result-line">';

  html+="<code>"+escapeHTML(item.code || "(Blank line)")+"</code>";

  html+="<p>"+(index+1)+". "+escapeHTML(item.explanation)+"</p>";

  html+="</div>";

 });

 html+="<h4>Study Notes</h4>";

 html+='<div class="note-text">'+escapeHTML(data.notes)+'</div>';

 result.innerHTML=html;

}


async function runAnalysis(){

 const code=getCode();

 if(!code.trim()){
  alert("Enter code in the Code Explainer first.");
  showPage("explainer");
  return;
 }

 const traceBox=document.getElementById("traceResult");
 const outputBox=document.getElementById("outputResult");

 traceBox.innerHTML="<p>Analysing code...</p>";
 outputBox.innerHTML="<p>Analysing code...</p>";

 try{

  const data=await postJSON("/api/analyze",{
   code:code,
   language:document.getElementById("language").value
  });

  latestAnalysis=data;

  renderTrace(data);
  renderOutput(data);

 }catch(error){

  traceBox.innerHTML="<p>"+escapeHTML(error.message)+"</p>";
  outputBox.innerHTML="<p>"+escapeHTML(error.message)+"</p>";

 }

}


function renderTrace(data){

 const box=document.getElementById("traceResult");

 if(!data.steps.length){

  box.innerHTML="<div class='empty'>No trace steps available. "+escapeHTML(data.message)+"</div>";
  return;

 }

 let html="";

 data.steps.forEach((step,index)=>{

  html+='<div class="step-card">';

  html+="<strong>Step "+(index+1)+"</strong>";

  html+="<p>"+escapeHTML(step.message)+"</p>";

  const vars=Object.entries(step.variables || {});

  if(vars.length){

   html+='<div class="variable-list">';

   vars.forEach(([key,value])=>{
    html+='<span class="variable">'+escapeHTML(key)+" = "+escapeHTML(value)+'</span>';
   });

   html+="</div>";

  }else{

   html+='<p>No variables recorded yet.</p>';

  }

  html+="</div>";

 });

 html+="<p style='color:var(--muted);font-size:12px'>"+escapeHTML(data.message)+"</p>";

 box.innerHTML=html;

}


function renderOutput(data){

 const box=document.getElementById("outputResult");

 let html="<h4>Program Output</h4>";

 if(data.output.length){

  html+='<pre style="white-space:pre-wrap;color:var(--green)">'+
   escapeHTML(data.output.join("\n"))+
   '</pre>';

 }else{

  html+="<p>No print output was generated.</p>";

 }

 html+="<h4>Analysis Status</h4>";

 html+="<p>"+escapeHTML(data.message)+"</p>";

 html+="<p style='font-size:11px;color:var(--muted)'>"+
  "This result comes from the restricted Python tracer, not from executing arbitrary source code."+
  "</p>";

 box.innerHTML=html;

}


function generateFlow(){

 const code=getCode();

 if(!code.trim()){
  alert("Enter code in the editor first.");
  showPage("explainer");
  return;
 }

 const lines=code.split("\n");

 const box=document.getElementById("flowResult");

 let nodes=[
  "flowchart TD",
  "A([Start])"
 ];

 let previous="A";
 let count=0;
 let decisions=0;

 lines.forEach(line=>{

  const s=line.trim();

  if(!s || s.startsWith("#") || s.startsWith("//")) return;

  count++;

  const id="N"+count;

  let label=s.substring(0,45).replace(/"/g,"'");

  if(/^(if|elif|else)\b/.test(s)){

   nodes.push(id+'{'+label+'}');

   nodes.push(previous+" --> "+id);

   const next="P"+count;

   nodes.push(next+'["Continue"]');

   nodes.push(id+" -->|Yes| "+next);

   nodes.push(id+" -->|No| "+next);

   previous=next;
   decisions++;

  }else if(/^(for|while)\b/.test(s)){

   nodes.push(id+'{"'+label+'"}');

   nodes.push(previous+" --> "+id);

   const next="P"+count;

   nodes.push(next+'["Loop body"]');

   nodes.push(id+" -->|Repeat| "+next);

   nodes.push(next+" -.-> "+id);

   previous=id;

  }else{

   nodes.push(id+'["'+label+'"]');

   nodes.push(previous+" --> "+id);

   previous=id;

  }

 });

 nodes.push("Z([End])");
 nodes.push(previous+" --> Z");

 box.innerHTML='<div class="mermaid">'+
  escapeHTML(nodes.join("\n"))+
  '</div>';

 try{

  mermaid.run({
   nodes:[box.querySelector(".mermaid")]
  });

 }catch(error){

  box.innerHTML="<p>Could not render the flowchart. Please try simpler code.</p>";

 }

}


const quizBank=[

 {
  q:"Which keyword is used to define a function in Python?",
  options:["class","def","return","loop"],
  answer:1,
  explanation:"The def keyword defines a function in Python."
 },

 {
  q:"Which statement is used to repeat instructions?",
  options:["if","return","for","import"],
  answer:2,
  explanation:"A for loop repeats instructions over a sequence."
 },

 {
  q:"What is the purpose of a return statement?",
  options:[
   "Display text",
   "Repeat a loop",
   "Send a result from a function",
   "Import a library"
  ],
  answer:2,
  explanation:"return sends a result back from a function."
 },

 {
  q:"Which data type represents True or False?",
  options:["String","Boolean","List","Integer"],
  answer:1,
  explanation:"Boolean values represent True or False."
 },

 {
  q:"Which function displays output in Python?",
  options:["input()","print()","range()","len()"],
  answer:1,
  explanation:"print() displays information in the output."
 },

 {
  q:"Which symbol is used for equality comparison in Python?",
  options:["=","==",":","+="],
  answer:1,
  explanation:"== checks whether two values are equal."
 },

 {
  q:"Which keyword is used to make a decision?",
  options:["if","import","def","break"],
  answer:0,
  explanation:"if checks a condition and chooses a program path."
 }

];


function startQuiz(){

 currentQuiz=quizBank.slice().sort(()=>Math.random()-.5).slice(0,5);

 quizAnswers={};

 renderQuiz();

}


function renderQuiz(){

 const box=document.getElementById("quizResult");

 let html="";

 currentQuiz.forEach((q,index)=>{

  html+='<div class="step-card">';

  html+="<strong>Question "+(index+1)+"</strong>";

  html+="<p>"+escapeHTML(q.q)+"</p>";

  q.options.forEach((option,i)=>{

   const selected=quizAnswers[index]===i;

   html+='<button class="quiz-option '+(selected?"selected":"")+'" '+
    'onclick="selectAnswer('+index+','+i+')" '+
    '>'+escapeHTML(option)+'</button>';

  });

  html+="</div>";

 });

 html+='<button class="primary" onclick="submitQuiz()">Submit Answers</button>';

 box.innerHTML=html;

}


function selectAnswer(question,option){

 quizAnswers[question]=option;

 renderQuiz();

}


function submitQuiz(){

 if(Object.keys(quizAnswers).length!==currentQuiz.length){

  alert("Please answer all questions.");
  return;

 }

 let score=0;

 let html="<h3>Quiz Results</h3>";

 currentQuiz.forEach((q,index)=>{

  const correct=quizAnswers[index]===q.answer;

  if(correct) score++;

  html+='<div class="step-card">';

  html+="<strong>Question "+(index+1)+": "+(correct?"Correct":"Incorrect")+"</strong>";

  html+="<p>"+escapeHTML(q.explanation)+"</p>";

  html+="</div>";

 });

 html+='<h3>Your Score: '+score+"/"+currentQuiz.length+'</h3>';

 html+='<button class="primary" onclick="startQuiz()">Try Again</button>';

 document.getElementById("quizResult").innerHTML=html;

}


function saveHistory(code,language){

 let history=getHistory();

 history.unshift({
  code:code,
  language:language,
  date:new Date().toLocaleString()
 });

 history=history.slice(0,30);

 localStorage.setItem("codexplain_history",JSON.stringify(history));

 updateHistoryCount();
 renderHistory();

}


function getHistory(){

 try{
  return JSON.parse(localStorage.getItem("codexplain_history") || "[]");
 }catch(error){
  return [];
 }

}


function updateHistoryCount(){

 document.getElementById("historyCount").textContent=getHistory().length;

}


function renderHistory(){

 const history=getHistory();

 const box=document.getElementById("historyList");

 if(!history.length){

  box.innerHTML='<div class="empty">No recent code yet. Explain a program to save it here.</div>';

  return;

 }

 let html="";

 history.forEach((item,index)=>{

  html+='<div class="history-item">';

  html+='<div><strong>'+escapeHTML(item.language)+'</strong>';

  html+='<br><small>'+escapeHTML(item.date)+'</small>';

  html+='<br><small>'+escapeHTML(item.code.substring(0,65))+'</small></div>';

  html+='<button class="secondary" onclick="restoreHistory('+index+')">Open</button>';

  html+="</div>";

 });

 box.innerHTML=html;

}


function restoreHistory(index){

 const item=getHistory()[index];

 if(!item) return;

 editor.setValue(item.code);

 document.getElementById("language").value=item.language;

 changeEditorMode();

 showPage("explainer");

}


function clearHistory(){

 if(!confirm("Clear all saved history?")) return;

 localStorage.removeItem("codexplain_history");

 updateHistoryCount();
 renderHistory();

}


function toggleTheme(){

 document.body.classList.toggle("light");

 const light=document.body.classList.contains("light");

 localStorage.setItem("codexplain_theme",light?"light":"dark");

 if(editor){

  editor.setOption("theme",light?"default":"material-darker");

 }

}


if(localStorage.getItem("codexplain_theme")==="light"){

 document.body.classList.add("light");

}


function clearCode(){

 editor.setValue("");

 document.getElementById("result").innerHTML=
  '<div class="empty">Your explanation will appear here.</div>';

 latestExplanation=null;
 latestAnalysis=null;

}


async function copyNotes(){

 if(!latestExplanation){

  alert("Generate an explanation first.");
  return;

 }

 const text=
  "CODEXPLAIN STUDY NOTES\n\n"+
  latestExplanation.overview+"\n\n"+
  latestExplanation.concepts.join("\n")+"\n\n"+
  latestExplanation.notes;

 try{

  await navigator.clipboard.writeText(text);
  alert("Notes copied successfully!");

 }catch(error){

  alert("Clipboard access is unavailable.");

 }

}


function downloadPDF(){

 if(!latestExplanation){

  alert("Generate an explanation first.");
  return;

 }

 if(!window.jspdf){

  alert("PDF library could not load. Check your internet connection.");
  return;

 }

 const {jsPDF}=window.jspdf;

 const doc=new jsPDF();

 let y=18;

 const margin=15;
 const width=180;

 function addText(text,size=10,color=[40,50,65]){

  doc.setFontSize(size);
  doc.setTextColor(...color);

  const lines=doc.splitTextToSize(String(text),width);

  if(y+lines.length*6>280){

   doc.addPage();
   y=18;

  }

  doc.text(lines,margin,y);
  y+=lines.length*6+3;

 }

 addText("CodeXplain - Study Notes",18,[35,110,190]);

 addText("Language: "+latestExplanation.language,11);

 addText("PROGRAM OVERVIEW",13,[35,110,190]);

 addText(latestExplanation.overview);

 addText("KEY CONCEPTS",13,[35,110,190]);

 latestExplanation.concepts.forEach(item=>addText("- "+item));

 addText("LINE-BY-LINE EXPLANATION",13,[35,110,190]);

 latestExplanation.lines.forEach((item,index)=>{

  addText((index+1)+". "+item.code,9,[20,125,160]);

  addText(item.explanation,9);

 });

 addText("STUDY NOTES",13,[35,110,190]);

 addText(latestExplanation.notes);

 doc.save("CodeXplain_Study_Notes.pdf");

}

</script>

</body>
</html>
"""


# =========================================================
# FLASK ROUTES
# =========================================================

@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/api/explain", methods=["POST"])
def explain():

    data = request.get_json(silent=True) or {}

    code = data.get("code", "")
    selected = data.get("language", "auto")

    if not isinstance(code, str) or not code.strip():
        return jsonify({"error": "Please provide code."}), 400

    if len(code) > 25000:
        return jsonify({"error": "Code must be under 25,000 characters."}), 400

    allowed = [
        "auto", "Python", "JavaScript", "Java",
        "C", "C++", "SQL", "HTML", "CSS"
    ]

    if selected not in allowed:
        return jsonify({"error": "Unsupported language."}), 400

    language = detect_language(code, selected)

    return jsonify(generate_explanation(code, language))


@app.route("/api/analyze", methods=["POST"])
def analyze():

    data = request.get_json(silent=True) or {}

    code = data.get("code", "")
    selected = data.get("language", "auto")

    if not isinstance(code, str) or not code.strip():
        return jsonify({"error": "Please provide code."}), 400

    if len(code) > 25000:
        return jsonify({"error": "Code must be under 25,000 characters."}), 400

    language = detect_language(code, selected)

    if language != "Python":
        return jsonify({
            "success": False,
            "output": [],
            "steps": [],
            "message": (
                "Step tracing and output prediction currently support "
                "Python only. Code explanation is available for the "
                "other supported languages."
            )
        })

    tracer = SafeTracer()

    result = tracer.run(code)

    return jsonify(result)


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Maximum file size is 2 MB."
    }), 413


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
