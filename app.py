import streamlit as st 
import numpy as np 
import os
from joblib import load

BASE_DIR = os.path.dirname(__file__)

model = load(os.path.join(BASE_DIR, "rf.pkl"))
scaler = load(os.path.join(BASE_DIR, "rf_scaler.pkl"))


st.title("Booking Cancellation Prediction System")
st.write("Enter details below:")



#Input

no_of_adults = st.number_input("Number of Adults", min_value = 0)

no_of_children = st.number_input("Number of Children", min_value = 0)

no_of_weekend_nights = st.number_input("Number of Weekend Nights", min_value = 0)

no_of_week_nights = st.number_input("Number of Week Nights", min_value = 0)

type_of_meal_plan = st.selectbox("Type of meal plan",options=[0, 1, 2,3],
    					format_func=lambda x: {
       					0: "Meal Plan 1",
        				1: "Meal Plan 2",
        				2: "Meal Plan 3",
						3: "Not Selected"
    					}[x]
				)	

required_car_parking_space = st.number_input("Required car parking space", min_value = 0)

room_type_reserved = st.selectbox("Room Type Reseved",options=[0, 1, 2,3,4,5,6],
    					format_func=lambda x: {
       					0: "Room_Type 1",
        				1: "Room_Type 2",
        				2: "Room_Type 3",
						3: "Room_Type 4",
						4: "Room_Type 5",
        				5: "Room_Type 6",
						6: "Room_Type 7"
    					}[x]
				)

lead_time = st.number_input("Lead time", min_value = 0)

market_segment_type =st.selectbox("Market segment type",options=[0, 1, 2,3,4],
    					format_func=lambda x: {
       					0: "Aviation",
        				1: "Complementary",
        				2: "Corporate",
						3: "Offline",
						4: "Online"
    					}[x]
				)

repeated_guest = st.number_input("Repeated guest", min_value = 0)

no_of_previous_cancellations = st.number_input("Number of previous cancellations", min_value = 0)

no_of_previous_bookings_not_canceled = st.number_input("Number of previous bookings not canceled", min_value = 0)

avg_price_per_room = st.number_input("Average price per room", min_value = 0)

no_of_special_requests = st.number_input("Number of special requests", min_value = 0)



if st.button("Predict"):
	input_data = np.array([[no_of_adults,no_of_children,no_of_weekend_nights,no_of_week_nights,type_of_meal_plan,required_car_parking_space,room_type_reserved,lead_time,market_segment_type,repeated_guest,no_of_previous_cancellations,no_of_previous_bookings_not_canceled,avg_price_per_room,no_of_special_requests]])

	input_scaled = scaler.transform(input_data)

	prediction = model.predict(input_scaled)[0]

	st.subheader("Prediction Result")

	if prediction == 1:
		st.error(f"⚠ Booking will be Cancelled")
	else:
		st.success(f"✅ Booking will NOT be Cancelled")

