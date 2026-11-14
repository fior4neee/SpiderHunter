#coding=utf8
import re
from dataclasses import dataclass, field
from typing import Optional, Any, Union, List, Dict
from abc import ABC

def remove_quote(text: str) -> str:
    """ 
    If the text is wrapped by a pair of quote symbols, remove them.
    In the middle of the text, the same quote symbol should remove the '/' escape character.
    """
    for quote in ['"', "'", "`"]:
        if text.startswith(quote) and text.endswith(quote):
            text = text[1:-1]
            text = text.replace(f"\\{quote}", quote)
            break
    return text.strip()


@dataclass
class Action(ABC):
    
    action_type: str = field(
        repr=False,
        metadata={"help": 'type of action, e.g. "exec_code", "create_file", "terminate"'}
    )


    @classmethod
    def get_action_description(cls) -> str:
        return """
Action: action format
Description: detailed definition of this action type.
Usage: example cases
Observation: the observation space of this action type.
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Any]:
        raise NotImplementedError

@dataclass
class Bash(Action):

    action_type: str = field(
        default="exec_code",
        init=False,
        repr=False,
        metadata={"help": 'type of action, c.f., "exec_code"'}
    )

    code: str = field(
        metadata={"help": 'command to execute'}
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Bash Action
* Signature: Bash(code="shell_command")
* Description: This action string will execute a valid shell command in the `code` field. Only non-interactive commands are supported. Commands like "vim" and viewing images directly (e.g., using "display") are not allowed.
* Example: Bash(code="ls -l")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        # Quote-aware parsing: handles ) inside the code string (e.g. python3 -c "open('file') ...")
        for quote in ['"', "'"]:
            pattern = r'Bash\(code=' + quote + r'((?:[^' + quote + r'\\]|\\.)*)' + quote + r'\)'
            matches = re.findall(pattern, text, flags=re.DOTALL)
            if matches:
                code = matches[-1]
                code = code.replace(f'\\{quote}', quote)
                return cls(code=code.strip())
        # Fallback: original non-greedy (unquoted or simple cases)
        matches = re.findall(r'Bash\(code=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            code = matches[-1]
            return cls(code=remove_quote(code))
        return None
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(code="{self.code}")'
    
    

@dataclass
class CreateFile(Action):

    action_type: str = field(
        default="create_file",
        init=False,
        repr=False,
        metadata={"help": 'type of action, c.f., "create_file"'}
    )

    code: str = field(
        metadata={"help": 'code to write into file'}
    )

    filepath: Optional[str] = field(
        default=None,
        metadata={"help": 'name of file to create'}
    )

    def __repr__(self) -> str:
        return f"CreateFile(filepath=\"{self.filepath}\"):\n```\n{self.code.strip()}\n```"

    @classmethod
    def get_action_description(cls) -> str:
        return """
## CreateFile
Signature: CreateFile(filepath="path/to/file"):
```
file_content
```
Description: This action will create a file in the field `filepath` with the content wrapped by paired ``` symbols. Make sure the file content is complete and correct. If the file already exists, you can only use EditFile to modify it.
Example: CreateFile(filepath="hello_world.py"):
```
print("Hello, world!")
```
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'CreateFile\(filepath=(.*?)\).*?```[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```', text, flags=re.DOTALL)
        if matches:
            filepath = matches[-1][0].strip()
            code = matches[-1][2].strip()
            return cls(code=code, filepath=remove_quote(filepath))
        # Also accept the format the model learned to copy from its own history
        # (an old duplicate __repr__ printed CreateFile like this), with either fence:
        #   CreateFile(filepath='x':        CreateFile(filepath='x':
        #   '''                             ```
        #   code                            code
        #   ''')                            ```
        #                                   )
        matches = re.findall(
            r"CreateFile\(filepath=(['\"])(.*?)\1\s*\)?\s*:?\s*('''|```)[ \t]*(?:\w+)?[ \t]*\r?\n(.*)\r?\n[ \t]*\3\s*\)?",
            text, flags=re.DOTALL,
        )
        if matches:
            filepath = matches[-1][1].strip()
            code = matches[-1][3].strip()
            return cls(code=code, filepath=filepath)
        return None

@dataclass
class EditFile(Action):
    action_type: str = field(default="edit_file",init=False,repr=False,metadata={"help": 'type of action, c.f., "edit_file"'})

    code: str = field(metadata={"help": 'code to write into file'})

    filepath: Optional[str] = field(default=None,metadata={"help": 'name of file to edit'})

    def __repr__(self) -> str:
        return f"EditFile(filepath=\"{self.filepath}\"):\n```\n{self.code.strip()}\n```"

    @classmethod
    def get_action_description(cls) -> str:
        return """
## EditFile
Signature: EditFile(filepath="path/to/file"):
```
file_content
```
Description: This action will overwrite the file specified in the filepath field with the content wrapped in paired ``` symbols. Normally, you need to read the file before deciding to use EditFile to modify it.
Example: EditFile(filepath="hello_world.py"):
```
print("Hello, world!")
```
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'EditFile\(filepath=(.*?)\).*?```[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```', text, flags=re.DOTALL)
        if matches:
            filepath = matches[-1][0].strip()
            code = matches[-1][2].strip()
            return cls(code=code, filepath=remove_quote(filepath))
        return None    



@dataclass
class LOCAL_DB_SQL(Action):

    action_type: str = field(default="sql_command",init=False,repr=False,metadata={"help": 'type of action, c.f., "sql_command"'})
    code: str = field(metadata={"help": 'SQL command to execute'})
    file_path: str = field(default=None,metadata={"help": 'path to the database file'})
    output: str = field(default=None, metadata={"help": 'output file path or "direct"'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## SQL Action
* Signature: LOCAL_DB_SQL(file_path="database.sqlite", command="sql_command", output="path/to/output_file.csv" or "direct")
* Description: Executes an SQL command on the specified database file(SQLITE or Duckdb). If `output` is set to a file path, the results are saved to this CSV file; if set to 'direct', results are displayed directly.
* Examples:
  - Example1: LOCAL_DB_SQL(file_path="data.sqlite", command="SELECT name FROM sqlite_master WHERE type='table'", output="directly")
  - Example2: LOCAL_DB_SQL(file_path="data.sqlite", command="SELECT * FROM users", output="users_output.csv")
"""
    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'LOCAL_DB_SQL\(file_path=(.*?), command=(.*?), output=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            file_path, command, output = (item.strip() for item in matches[-1])
            return cls(file_path=remove_quote(file_path), code=remove_quote(command), output=remove_quote(output))
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(file_path="{self.file_path}", command="{self.code}", output="{self.output}")'
    

@dataclass
class BIGQUERY_EXEC_SQL(Action):
    action_type: str = field(default="execute_bigquery_SQL",init=False,repr=False,metadata={"help": 'type of action, c.f., "exec_bq_sql"'})
    sql_query: str = field(metadata={"help": 'SQL query to execute'})
    is_save: bool = field(metadata={"help": 'whether to save result to CSV'})
    save_path: str = field(default=None, metadata={"help": 'path where the output CSV file is saved if is_save is True'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## BIGQUERY_EXEC_SQL Action
* Signature: BIGQUERY_EXEC_SQL(sql_query="SELECT * FROM your_table", is_save=True, save_path="/workspace/output_file.csv")
* Description: Executes a SQL query on Google Cloud BigQuery. If `is_save` is True, the results are saved to a specified CSV file; otherwise, results are printed.
If you estimate that the number of returned rows is small, you can set is_save=False, to directly view the results. If you estimate that the number of returned rows is large, be sure to set is_save = True.
The `save_path` CSV must be under the `/workspace` directory.
* Examples:
  - Example1: BIGQUERY_EXEC_SQL(sql_query="SELECT count(*) FROM sales", is_save=False)
  - Example2: BIGQUERY_EXEC_SQL(sql_query="SELECT user_id, sum(purchases) FROM transactions GROUP BY user_id", is_save=True, save_path="/workspace/result.csv")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional['BIGQUERY_EXEC_SQL']:
        pattern = r'BIGQUERY_EXEC_SQL\(sql_query=(?P<quote>\"\"\"|\"|\'|\"\"|\'\')(.*?)(?P=quote), is_save=(True|False)(, save_path=(?P<quote2>\"|\'|\"\"|\'\')(.*?)(?P=quote2))?\)'
        
        match = re.search(pattern, text, flags=re.DOTALL)
        if match:
            sql_query = match.group(2).strip()  # Capturing the SQL query part
            is_save = match.group(3).strip().lower() == 'true'  # Determining is_save
            save_path = match.group(6) if match.group(6) else ""  # Optional save_path handling
            
            return cls(sql_query=sql_query, is_save=is_save, save_path=save_path)
        return None



    def __repr__(self) -> str:
        save_info = f', save_path="{self.save_path}"' if self.is_save else ""
        return f'BIGQUERY_EXEC_SQL(sql_query="{self.sql_query}", is_save={self.is_save}{save_info})'



@dataclass
class SNOWFLAKE_EXEC_SQL(Action):
    action_type: str = field(default="execute_snowflake_SQL", init=False, repr=False, metadata={"help": 'type of action, c.f., "exec_sf_sql"'})
    sql_query: str = field(metadata={"help": 'SQL query to execute'})
    is_save: bool = field(metadata={"help": 'whether to save result to CSV'})
    save_path: str = field(default=None, metadata={"help": 'path where the output CSV file is saved if is_save is True'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## SNOWFLAKE_EXEC_SQL Action
* Signature: SNOWFLAKE_EXEC_SQL(sql_query="SELECT * FROM your_table", is_save=True, save_path="/workspace/output_file.csv")
* Description: Executes a SQL query on Snowflake. If `is_save` is True, the results are saved to a specified CSV file; otherwise, results are printed.
If you estimate that the number of returned rows is small, you can set is_save=False, to directly view the results. If you estimate that the number of returned rows is large, be sure to set is_save = True.
The `save_path` CSV must be under the `/workspace` directory.
* Examples:
  - Example1: SNOWFLAKE_EXEC_SQL(sql_query="SELECT count(*) FROM sales", is_save=False)
  - Example2: SNOWFLAKE_EXEC_SQL(sql_query="SELECT user_id, sum(purchases) FROM transactions GROUP BY user_id", is_save=True, save_path="/workspace/result.csv")
"""

    # @classmethod
    # def parse_action_from_text(cls, text: str) -> Optional['SNOWFLAKE_EXEC_SQL']:
    #     pattern = r'SNOWFLAKE_EXEC_SQL\(sql_query=(?P<quote>\"\"\"|\"|\'|\"\"|\'\')(.*?)(?P=quote), is_save=(True|False)(, save_path=(?P<quote2>\"|\'|\"\"|\'\')(.*?)(?P=quote2))?\)'
        
    #     match = re.search(pattern, text, flags=re.DOTALL)
    #     if match:
    #         sql_query = match.group(2).strip()  # Capturing the SQL query part
    #         is_save = match.group(3).strip().lower() == 'true'  # Determining is_save
    #         save_path = match.group(6) if match.group(6) else ""  # Optional save_path handling
            
    #         return cls(sql_query=sql_query, is_save=is_save, save_path=save_path)
    #     return None

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional['SNOWFLAKE_EXEC_SQL']:
        pattern = r'''
            SNOWFLAKE_EXEC_SQL\(
                \s*sql_query\s*=\s*
                (?P<quote_sql>\"\"\"|\"|\'\'\'|\'|\"\"\")  # Match opening quote for sql_query
                (?P<sql_query>.*?)
                (?<!\\)(?P=quote_sql)                      # Match closing quote for sql_query
                ,\s*is_save\s*=\s*
                (?P<is_save>True|False)
                (?:,\s*save_path\s*=\s*
                    (?P<quote_path>\"\"\"|\"|\'\'\'|\'|\"\"\")  # Match opening quote for save_path
                    (?P<save_path>.*?)
                    (?<!\\)(?P=quote_path)                     # Match closing quote for save_path
                )?
                \s*\)
        '''
        # Use re.VERBOSE to allow multiline and commented pattern
        match = re.search(pattern, text, flags=re.DOTALL | re.VERBOSE)
        if match:
            # Extracting sql_query
            sql_query_raw = match.group('sql_query')
            sql_query = sql_query_raw.replace(r'\"', '"').replace(r"\'", "'").replace('\\\\', '\\')

            # Extracting is_save
            is_save_str = match.group('is_save')
            is_save = is_save_str.strip().lower() == 'true'

            # Extracting save_path if present
            save_path = ""
            if match.group('save_path'):
                save_path_raw = match.group('save_path')
                save_path = save_path_raw.replace(r'\"', '"').replace(r"\'", "'").replace('\\\\', '\\')

            return cls(sql_query=sql_query, is_save=is_save, save_path=save_path)
        return None


    def __repr__(self) -> str:
        save_info = f', save_path="{self.save_path}"' if self.is_save else ""
        return f'SNOWFLAKE_EXEC_SQL(sql_query="{self.sql_query}", is_save={self.is_save}{save_info})'


    
    
    
@dataclass
class BQ_GET_TABLES(Action):

    action_type: str = field(default="get_tables",init=False,repr=False,metadata={"help": 'type of action, c.f., "get_tables"'})

    database_name: str = field(metadata={"help": 'Google Cloud project name'})

    dataset_name: str = field(metadata={"help": 'Dataset name within the project'})

    save_path: str = field(metadata={"help": 'path where the output CSV file is saved'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## GET_TABLES Action
* Signature: GET_TABLES(database_name="your_database_name", dataset_name="your_dataset_name", save_path="path/to/output_file.csv")
* Description: Executes a query to fetch all table names and their corresponding DDL from the specified dataset in Google Cloud BigQuery. The results are saved to the specified CSV file.
  - The BigQuery id of a table is usually in the form of database_name.dataset_name.table_name. This action mainly focuses on the tables under dataset_name.
* Examples:
  - Example1: GET_TABLES(database_name="bigquery-public-data", dataset_name="new_york", save_path="dataset_metadata.csv")
"""
    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'GET_TABLES\(database_name=(.*?), dataset_name=(.*?), save_path=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            database_name, dataset_name, save_path = (item.strip() for item in matches[-1])
            return cls(database_name=remove_quote(database_name), dataset_name=remove_quote(dataset_name), save_path=remove_quote(save_path))
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(database_name="{self.database_name}", dataset_name="{self.dataset_name}", save_path="{self.save_path}")'
    
    
@dataclass
class BQ_GET_TABLE_INFO(Action):

    action_type: str = field(default="get_table_info",init=False,repr=False,metadata={"help": 'type of action, c.f., "get_table_info"'})

    database_name: str = field(metadata={"help": 'Google Cloud project name'})

    dataset_name: str = field(metadata={"help": 'Dataset name within the project'})

    table: str = field(metadata={"help": 'Name of the table to fetch information from'})

    save_path: str = field(metadata={"help": 'path where the output CSV file is saved'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## GET_TABLE_INFO Action
* Signature: GET_TABLE_INFO(database_name="your_database_name", dataset_name="your_dataset_name", table="table_name", save_path="path/to/output_file.csv")
* Description: Executes a query to fetch all column information (field path, data type, and description) from the specified table in the dataset in Google Cloud BigQuery. The results are saved to the specified CSV file.
 - The BigQuery id of a table is usually in the form of database_name.dataset_name.table_name.
* Examples:
  - Example1: GET_TABLE_INFO(database_name="bigquery-public-data", dataset_name="samples", table="shakespeare", save_path="shakespeare_info.csv")
"""
    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'GET_TABLE_INFO\(database_name=(.*?), dataset_name=(.*?), table=(.*?), save_path=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            database_name, dataset_name, table, save_path = (item.strip() for item in matches[-1])
            return cls(database_name=remove_quote(database_name), dataset_name=remove_quote(dataset_name), table=remove_quote(table), save_path=remove_quote(save_path))
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(database_name="{self.database_name}", dataset_name="{self.dataset_name}", table="{self.table}", save_path="{self.save_path}")'


@dataclass
class BQ_SAMPLE_ROWS(Action):

    action_type: str = field(default="bq_sample_rows",init=False,repr=False,metadata={"help": 'type of action, c.f., "bq_sample_rows"'})

    database_name: str = field(metadata={"help": 'Google Cloud project name'})

    dataset_name: str = field(metadata={"help": 'Dataset name within the project'})

    table: str = field(metadata={"help": 'Name of the table to sample data from'})

    row_number: int = field(metadata={"help": 'Number of rows to sample'})

    save_path: str = field(metadata={"help": 'path where the output JSON file is saved'})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## BQ_SAMPLE_ROWS Action
* Signature: BQ_SAMPLE_ROWS(database_name="your_database_name", dataset_name="your_dataset_name", table="table_name", row_number=3, save_path="path/to/output_file.json")
* Description: Executes a query to sample a specified number of rows from the table in the dataset in Google Cloud BigQuery using the TABLESAMPLE SYSTEM method. The results are saved in JSON format to the specified path.
* Examples:
  - Example1: BQ_SAMPLE_ROWS(database_name="bigquery-public-data", dataset_name="samples", table="shakespeare", row_number=3, save_path="shakespeare_sample_data.json")
"""
    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'BQ_SAMPLE_ROWS\(database_name=(.*?), dataset_name=(.*?), table=(.*?), row_number=(.*?), save_path=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            database_name, dataset_name, table, row_number, save_path = (item.strip() for item in matches[-1])
            return cls(database_name=remove_quote(database_name), dataset_name=remove_quote(dataset_name), table=remove_quote(table), row_number=int(row_number), save_path=remove_quote(save_path))
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(database_name="{self.database_name}", dataset_name="{self.dataset_name}", table="{self.table}", row_number={self.row_number}, save_path="{self.save_path}")'
    


@dataclass
class Terminate(Action):

    action_type: str = field(
        default="terminate",
        init=False,
        repr=False,
        metadata={"help": "terminate action representing the task is finished, or you think it is impossible for you to complete the task"}
    )

    output: Optional[str] = field(
        default=None,
        metadata={"help": "answer to the task or output file path or 'FAIL', if exists"}
    )

    code : str = field(
        default=''
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Terminate Action
* Signature: Terminate(output="literal_answer_or_output_path")
* Description: This action denotes the completion of the entire task and returns the output file/folder path of the answer. The answer must be saved in a CSV file, and you should tell me the file name.
* Examples:
  - Example1: Terminate(output="result.csv")
"""

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(output="{self.output}")'

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'Terminate\(output=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            output = matches[-1]
            return cls(output=remove_quote(output))
        return None


# =====================================================================
# AGEMEM MEMORY TOOLS
# =====================================================================

@dataclass
class Add_memory(Action):
    action_type: str = field(default="add_memory", init=False, repr=False)
    content: str = field(default="", metadata={"help": "High-signal string content to store in LTM"})
    metadata: Dict[str, Any] = field(default_factory=dict, metadata={"help": "Metadata tags dict"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Add_memory Action
* Signature: Add_memory(content="schema or rule definition", metadata={"tag": "value"})
* Description: Inserts a new high-signal string and its metadata tags into the Long-Term Memory vector database M_t.
* Example: Add_memory(content="events_20201201 contains user_pseudo_id and event_name columns", metadata={"type": "schema", "table": "events"})
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Add_memory\(content=(?P<quote>\"\"\"|\"|\')(.*?)(?P=quote)(?:,\s*metadata=(.*?))?\)', text, flags=re.DOTALL)
        if match:
            content = match.group(2).strip()
            meta_str = match.group(3)
            meta_dict = {}
            if meta_str:
                try:
                    import ast
                    meta_dict = ast.literal_eval(meta_str.strip())
                except Exception:
                    meta_dict = {"raw": meta_str.strip()}
            return cls(content=remove_quote(content), metadata=meta_dict)
        return None

    def __repr__(self) -> str:
        return f'Add_memory(content="{self.content}", metadata={self.metadata})'


@dataclass
class Submit_plan(Action):
    action_type: str = field(default="submit_plan", init=False, repr=False)
    plan: Dict[str, Any] = field(default_factory=dict, metadata={"help": "Query plan dict"})
    parse_error: str = field(default="", repr=False, compare=False)

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Submit_plan Action
* Signature: Submit_plan(plan={"tables": [...], "join_keys": [...], "filters": [...], "output_columns": [...], "grain": "..."})
* Description: Submits your query plan for checking before you write the answer. `tables` are the tables you will read, `join_keys` say how they join ("a.col = b.col", empty for one table), `filters` are dicts with `column` and the exact `value` you saw in the data, `output_columns` are the columns of the answer, and `grain` says what one row of the answer is. For a table split into dated shards, write it once with a wildcard ("dataset.events_*") instead of listing every shard. The plan is checked against the database: tables and columns must exist and filter values must have appeared in a query result. If it is rejected you are told why and can submit again.
* Example: Submit_plan(plan={"tables": ["covid19_open_data.covid19_open_data"], "join_keys": [], "filters": [{"column": "country_name", "value": "United States of America"}], "output_columns": ["date", "growth_rate"], "grain": "one row per date"})
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Submit_plan\(\s*(?:plan\s*=\s*)?(\{.*\})\s*\)', text, flags=re.DOTALL)
        if not match:
            return None
        raw = match.group(1)
        import ast, json
        for loader in (ast.literal_eval, json.loads):
            try:
                plan = loader(raw)
                if isinstance(plan, dict):
                    return cls(plan=plan)
            except Exception:
                continue
        return cls(plan={}, parse_error="The plan could not be read: it must be one valid Python/JSON dict.")

    def __repr__(self) -> str:
        return f'Submit_plan(plan={self.plan})'


@dataclass
class Update_memory(Action):
    action_type: str = field(default="update_memory", init=False, repr=False)
    memory_id: str = field(default="", metadata={"help": "Unique ID of the memory entry"})
    content: str = field(default="", metadata={"help": "Updated string content for LTM"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Update_memory Action
* Signature: Update_memory(memory_id="mem_12345678", content="updated content string")
* Description: Modifies an existing memory entry in M_t when rules or schemas change.
* Example: Update_memory(memory_id="mem_a1b2c3d4", content="Updated table schema description")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Update_memory\(memory_id=(.*?), content=(?P<quote>\"\"\"|\"|\')(.*?)(?P=quote)\)', text, flags=re.DOTALL)
        if match:
            memory_id = remove_quote(match.group(1).strip())
            content = remove_quote(match.group(3).strip())
            return cls(memory_id=memory_id, content=content)
        return None

    def __repr__(self) -> str:
        return f'Update_memory(memory_id="{self.memory_id}", content="{self.content}")'


@dataclass
class Delete_memory(Action):
    action_type: str = field(default="delete_memory", init=False, repr=False)
    memory_id: str = field(default="", metadata={"help": "Unique ID of memory entry to expunge"})
    confirmation: bool = field(default=True, metadata={"help": "Confirmation flag"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Delete_memory Action
* Signature: Delete_memory(memory_id="mem_12345678", confirmation=True)
* Description: Permanently expels stale or incorrect entries from Long-Term Memory M_t.
* Example: Delete_memory(memory_id="mem_a1b2c3d4", confirmation=True)
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Delete_memory\(memory_id=(.*?)(?:,\s*confirmation=(True|False))?\)', text, flags=re.DOTALL)
        if match:
            memory_id = remove_quote(match.group(1).strip())
            conf_str = match.group(2)
            confirmation = conf_str.lower() == 'true' if conf_str else True
            return cls(memory_id=memory_id, confirmation=confirmation)
        return None

    def __repr__(self) -> str:
        return f'Delete_memory(memory_id="{self.memory_id}", confirmation={self.confirmation})'


@dataclass
class Retrieve_memory(Action):
    action_type: str = field(default="retrieve_memory", init=False, repr=False)
    query: str = field(default="", metadata={"help": "Semantic query string to search M_t"})
    top_k: int = field(default=3, metadata={"help": "Number of top matching memories to retrieve"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Retrieve_memory Action
* Signature: Retrieve_memory(query="search terms or schema description", top_k=3)
* Description: Performs semantic vector similarity search over Long-Term Memory M_t and injects top-k matched entries directly into active prompt context C_t.
* Example: Retrieve_memory(query="ga4 ecommerce purchase table schema", top_k=3)
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Retrieve_memory\(query=(?P<quote>\"\"\"|\"|\')(.*?)(?P=quote)(?:,\s*top_k=(\d+))?\)', text, flags=re.DOTALL)
        if match:
            query = remove_quote(match.group(2).strip())
            top_k_str = match.group(3)
            top_k = int(top_k_str) if top_k_str else 3
            return cls(query=query, top_k=top_k)
        return None

    def __repr__(self) -> str:
        return f'Retrieve_memory(query="{self.query}", top_k={self.top_k})'


@dataclass
class Summary_context(Action):
    action_type: str = field(default="summary_context", init=False, repr=False)
    span: str = field(default="all", metadata={"help": "Range of dialogue history to compress e.g. 'all' or '5'"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Summary_context Action
* Signature: Summary_context(span="all")
* Description: Compresses a specified range of dialogue history (e.g. 'all' or last 'N' turns) into a concise LLM-generated summary, reclaiming context window tokens.
* Example: Summary_context(span="all")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Summary_context\(span=(.*?)\)', text, flags=re.DOTALL)
        if match:
            span = remove_quote(match.group(1).strip())
            return cls(span=span)
        return None

    def __repr__(self) -> str:
        return f'Summary_context(span="{self.span}")'


@dataclass
class Filter_context(Action):
    action_type: str = field(default="filter_context", init=False, repr=False)
    criteria: str = field(default="", metadata={"help": "Semantic or pattern criteria to purge matching messages"})

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Filter_context Action
* Signature: Filter_context(criteria="text or topic pattern to purge")
* Description: Scans active context C_t and purges messages containing semantic matches to the criteria, suppressing noise.
* Example: Filter_context(criteria="irrelevant distractor topic")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        match = re.search(r'Filter_context\(criteria=(?P<quote>\"\"\"|\"|\')(.*?)(?P=quote)\)', text, flags=re.DOTALL)
        if match:
            criteria = remove_quote(match.group(2).strip())
            return cls(criteria=criteria)
        return None

    def __repr__(self) -> str:
        return f'Filter_context(criteria="{self.criteria}")'


def get_memory_tools_json_schemas() -> List[Dict[str, Any]]:
    """
    Returns OpenAI / JSON schema tool definitions for all 6 AgeMem memory actions.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "Add_memory",
                "description": "Inserts a new high-signal string and its metadata tags into the Long-Term Memory vector database M_t.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "High-signal string content (e.g. DDL schema, join path, business logic)"},
                        "metadata": {"type": "object", "description": "Metadata key-value tags"}
                    },
                    "required": ["content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Update_memory",
                "description": "Modifies an existing memory entry in M_t when rules or schemas change.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "ID of memory entry"},
                        "content": {"type": "string", "description": "Updated content string"}
                    },
                    "required": ["memory_id", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Delete_memory",
                "description": "Permanently expels stale or incorrect entries from Long-Term Memory M_t.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "ID of memory entry to delete"},
                        "confirmation": {"type": "boolean", "description": "Confirmation flag"}
                    },
                    "required": ["memory_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Retrieve_memory",
                "description": "Performs semantic vector similarity search over M_t and injects top-k matched entries directly into active prompt context C_t.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Semantic query string"},
                        "top_k": {"type": "integer", "description": "Number of matching entries to retrieve", "default": 3}
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Summary_context",
                "description": "Compresses a specified range of dialogue history into a concise summary, reclaiming context window tokens.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "span": {"type": "string", "description": "Span of dialogue to summarize ('all' or number of turns)", "default": "all"}
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "Filter_context",
                "description": "Scans active context C_t and purges messages containing semantic matches to criteria, suppressing noise.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "criteria": {"type": "string", "description": "Search pattern or criteria to purge matching messages"}
                    },
                    "required": ["criteria"]
                }
            }
        }
    ]
