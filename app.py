import gradio as gr
import pandas as pd
import joblib

model=joblib.load("loan_model.pkl")
def predict_loan_status(person_age,person_education,person_gender,person_income,person_emp_exp,person_home_ownership,loan_amnt,loan_intent,loan_int_rate,loan_percent_income,cb_person_cred_hist_length,credit_score,previous_loan_defaults_on_file):
  input_data = pd.DataFrame([{"person_age":person_age,
                              "person_gender":person_gender,
                              "person_education":person_education,
                              "person_income":person_income,
                              "person_emp_exp": person_emp_exp,
                              "person_home_ownership":person_home_ownership,
                              "loan_amnt":loan_amnt,
                              "loan_intent":loan_intent,
                              "loan_int_rate":loan_int_rate,
                              "loan_percent_income":loan_percent_income,
                              "cb_person_cred_hist_length":cb_person_cred_hist_length,
                              "credit_score":credit_score,
                              "previous_loan_defaults_on_file":previous_loan_defaults_on_file
                              }])
  prediction=model.predict(input_data)[0]
  if prediction ==1:
    return "approved"
  else:
    return "rejected"


app=gr.Interface( fn= predict_loan_status, inputs=[
    gr.Number(label="Person Age"),
    gr.Dropdown(["male","female"],label="Gender"),
    gr.Dropdown(["High School","Associate", "Bachelor", "Master", "Doctorate"], label="Education"),
    gr.Number(label="Person Income"),
    gr.Number(label="Employment Experience"),
    gr.Dropdown(["RENT","OWN","MORTGAGE","OTHER"],label= "Home Ownership"),
    gr.Number(label="Loan Amount"),
    gr.Dropdown(["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"], label="Loan Intent"),
    gr.Number(label="Loan Interest Rate"),
    gr.Number(label="Loan Percent Income"),
    gr.Number(label= "Credit History lenght"),
    gr.Number(label="Credit Score"),
    gr.Dropdown(["Yes","No"], label="Previous Loan Defaults")

],
                  outputs="text",
                  title="loan approve prediction",
                  description="details to predict loan status")

app.launch()