from pydantic import BaseModel, Field


class User(BaseModel):
    name: str = Field(description="The user's full name",
                      example=['Yasin', 'Ali'])


user = User(
    id='1',
    name='Yasin',
    age='25'
)

print(user)
