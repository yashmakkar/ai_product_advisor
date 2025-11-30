from langchain.tools import tool
from datetime import date

@tool
def today_date_day() -> str:
    """Returns Today's Date and Day Name"""
    current_date = date.today()
    day = current_date.strftime("%A")
    return f"Date: {current_date}, Day: {day}"


if __name__ == "__main__":
    print(today_date_day.invoke(""))