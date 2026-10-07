import numpy as np
import matplotlib.pyplot as plt

def simulate_debt(initial_debt, upfront_payment, monthly_payment, monthly_interest_rate):
    """
    Simulate the repayment of a debt with a fixed monthly interest rate.

    :param initial_debt: Initial amount of debt
    :param upfront_payment: Amount paid at the start
    :param monthly_payment: Fixed amount paid each month
    :param monthly_interest_rate: Monthly interest rate (as a decimal, e.g., 0.0229 for 2.29%)
    :return: Lists of months and remaining debt for plotting
    """
    debt = initial_debt - upfront_payment
    months = 0
    debt_over_time = [debt]
    time = [0]

    while debt > 0:
        # Apply interest
        interest = (monthly_interest_rate) * debt / 12
        debt += interest
        # Subtract monthly payment
        debt -= monthly_payment
        # Ensure debt doesn't go negative
        debt = max(debt, 0)
        months += 1
        debt_over_time.append(debt)
        time.append(months)

    return time, debt_over_time

# Example parameters
initial_debt = 41000  # Example: €50,000
upfront_payment = 16000  # Example: €5,000 paid at the start
monthly_payment = 750    # Example: €1,000 paid each month
monthly_interest_rate = 0.0229  # 2.29% per month

# Run simulation
time, debt = simulate_debt(initial_debt, upfront_payment, monthly_payment, monthly_interest_rate)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(time, debt, marker='o', linestyle='-', color='b')
plt.title("Student Debt Repayment Over Time")
plt.xlabel("Months")
plt.ylabel("Remaining Debt (€)")
plt.grid(True)
plt.axhline(0, color='r', linestyle='--')
plt.show()

# Print summary
total_months = time[-1]
total_paid = upfront_payment + monthly_payment * total_months
total_interest = total_paid - initial_debt

print(f"Initial debt: €{initial_debt:,.2f}")
print(f"Upfront payment: €{upfront_payment:,.2f}")
print(f"Monthly payment: €{monthly_payment:,.2f}")
print(f"Monthly interest rate: {monthly_interest_rate*100:.2f}%")
print(f"Time to repay: {total_months} months ({total_months/12:.1f} years)")
print(f"Total paid: €{total_paid:,.2f}")
print(f"Total interest paid: €{total_interest:,.2f}")