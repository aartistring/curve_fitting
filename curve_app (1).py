import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Page Setup
st.set_page_config(page_title="BE IT: Curve Fitting by Least Squares", layout="wide")
st.title("📈 Curve Fitting by the Method of Least Squares")
st.markdown("**Syllabus Module:** Straight Lines, Second-Degree Parabola, and General Curves (Exponential, Power & Polynomials)")

# Sidebar Settings (GTU Quick Examples Only — No API Key)
with st.sidebar:
    st.header("📚 GTU Sample Datasets")
    sample_choice = st.selectbox("Load Example Dataset:", [
        "Custom Input",
        "GTU Straight Line (y = a + bx)",
        "GTU Second-Degree Parabola (y = a + bx + cx²)",
        "GTU Exponential Curve (y = a·e^(bx))",
        "GTU Power Curve (y = a·x^b)"
    ])
    st.markdown("---")
    st.markdown(
        "**Curves Covered:**\n"
        "- Straight Line ($y = a + bx$)\n"
        "- 2nd Degree Parabola ($y = a + bx + cx^2$)\n"
        "- Exponential ($y = ae^{bx}$)\n"
        "- Power Curve ($y = ax^b$)\n"
        "- General $n$-th Degree Polynomial"
    )

# Default Data Logic based on Sidebar Selection
if sample_choice == "GTU Straight Line (y = a + bx)":
    default_x = "0, 1, 2, 3, 4"
    default_y = "1, 1.8, 3.3, 4.5, 6.3"
elif sample_choice == "GTU Second-Degree Parabola (y = a + bx + cx²)":
    default_x = "1, 2, 3, 4, 5"
    default_y = "10, 12, 13, 16, 19"
elif sample_choice == "GTU Exponential Curve (y = a·e^(bx))":
    default_x = "1, 2, 3, 4, 5, 6"
    default_y = "1.6, 4.5, 13.8, 40.2, 125, 300"
elif sample_choice == "GTU Power Curve (y = a·x^b)":
    default_x = "1, 2, 3, 4, 5"
    default_y = "0.5, 2, 4.5, 8, 12.5"
else:
    default_x = "1, 2, 3, 4, 5"
    default_y = "2, 5, 10, 17, 26"

# Main User Inputs
col_in1, col_in2 = st.columns(2)
with col_in1:
    x_input = st.text_input("Enter X values (comma-separated):", value=default_x)
with col_in2:
    y_input = st.text_input("Enter Y values (comma-separated):", value=default_y)

col_cfg1, col_cfg2 = st.columns([2, 1])
with col_cfg1:
    curve_type = st.selectbox(
        "Select Curve Type to Fit:",
        [
            "1. Straight Line (y = a + bx)",
            "2. Second Degree Parabola (y = a + bx + cx²)",
            "3. Exponential Curve (y = a·e^(bx))",
            "4. Power Curve (y = a·x^b)",
            "5. General n-th Degree Polynomial"
        ]
    )
with col_cfg2:
    predict_x = st.number_input("Estimate Y at X = (Optional):", value=6.0)

poly_deg = 3
if "5. General" in curve_type:
    poly_deg = st.slider("Select Polynomial Degree (n):", min_value=1, max_value=6, value=3)

if st.button("Fit Curve & Generate Solution", type="primary"):
    try:
        x = np.array([float(i.strip()) for i in x_input.split(",") if i.strip()])
        y = np.array([float(i.strip()) for i in y_input.split(",") if i.strip()])

        if len(x) != len(y):
            st.error(f"Mismatch: You entered {len(x)} X-values and {len(y)} Y-values. Both must have equal length.")
            st.stop()
        if len(x) < 2:
            st.error("Please enter at least 2 data points.")
            st.stop()

        n = len(x)
        x_min = min(np.min(x), predict_x) - 0.5
        x_max = max(np.max(x), predict_x) + 0.5
        x_smooth = np.linspace(x_min, x_max, 300)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1.15, 1])

        # ------------------------------------------------------------------
        # CASE 1: STRAIGHT LINE (y = a + bx)
        # ------------------------------------------------------------------
        if "1. Straight Line" in curve_type:
            b, a = np.polyfit(x, y, 1)
            y_pred = a + b * x
            y_smooth = a + b * x_smooth
            y_est = a + b * predict_x

            with res_col1:
                st.subheader("📝 Step-by-Step Numerical Solution")
                st.success(f"**Fitted Equation:** $y = {a:.4f} + ({b:.4f})x$")
                st.info(f"**Estimated Value:** At $x = {predict_x}$, $y = {y_est:.4f}$")

                df_table = pd.DataFrame({
                    "x": x,
                    "y": y,
                    "x²": x**2,
                    "xy": x * y,
                    "Fitted y": np.round(y_pred, 4)
                })
                st.write("**Summation Table:**")
                st.dataframe(df_table, use_container_width=True)

                st.latex(rf"""
                \begin{{aligned}}
                \sum x &= {np.sum(x):.4f}, \quad \sum y = {np.sum(y):.4f} \\
                \sum x^2 &= {np.sum(x**2):.4f}, \quad \sum xy = {np.sum(x*y):.4f}
                \end{{aligned}}
                """)

                st.write("**Normal Equations:**")
                st.latex(rf"""
                \begin{{cases}}
                {n}a + ({np.sum(x):.2f})b = {np.sum(y):.2f} \\
                ({np.sum(x):.2f})a + ({np.sum(x**2):.2f})b = {np.sum(x*y):.2f}
                \end{{cases}}
                """)
                st.write(f"**Constants:** $a = {a:.4f}$, $b = {b:.4f}$")

        # ------------------------------------------------------------------
        # CASE 2: SECOND DEGREE PARABOLA (y = a + bx + cx^2)
        # ------------------------------------------------------------------
        elif "2. Second Degree Parabola" in curve_type:
            if n < 3:
                st.error("At least 3 data points are required for a parabola.")
                st.stop()

            c, b, a = np.polyfit(x, y, 2)
            y_pred = a + b * x + c * (x**2)
            y_smooth = a + b * x_smooth + c * (x_smooth**2)
            y_est = a + b * predict_x + c * (predict_x**2)

            with res_col1:
                st.subheader("📝 Step-by-Step Numerical Solution")
                st.success(f"**Fitted Parabola:** $y = {a:.4f} + ({b:.4f})x + ({c:.4f})x^2$")
                st.info(f"**Estimated Value:** At $x = {predict_x}$, $y = {y_est:.4f}$")

                df_table = pd.DataFrame({
                    "x": x,
                    "y": y,
                    "x²": x**2,
                    "x³": x**3,
                    "x⁴": x**4,
                    "xy": x * y,
                    "x²y": (x**2) * y
                })
                st.write("**Summation Table:**")
                st.dataframe(df_table, use_container_width=True)

                st.write("**Normal Equations:**")
                st.latex(rf"""
                \begin{{cases}}
                {n}a + ({np.sum(x):.2f})b + ({np.sum(x**2):.2f})c = {np.sum(y):.2f} \\
                ({np.sum(x):.2f})a + ({np.sum(x**2):.2f})b + ({np.sum(x**3):.2f})c = {np.sum(x*y):.2f} \\
                ({np.sum(x**2):.2f})a + ({np.sum(x**3):.2f})b + ({np.sum(x**4):.2f})c = {np.sum((x**2)*y):.2f}
                \end{{cases}}
                """)
                st.write(f"**Constants:** $a = {a:.4f}$, $b = {b:.4f}$, $c = {c:.4f}$")

        # ------------------------------------------------------------------
        # CASE 3: EXPONENTIAL CURVE (y = a * e^(bx))
        # ------------------------------------------------------------------
        elif "3. Exponential Curve" in curve_type:
            if np.any(y <= 0):
                st.error("Exponential fitting requires all Y values to be strictly positive (Y > 0).")
                st.stop()

            Y_log = np.log(y)
            b, A = np.polyfit(x, Y_log, 1)
            a = np.exp(A)

            y_pred = a * np.exp(b * x)
            y_smooth = a * np.exp(b * x_smooth)
            y_est = a * np.exp(b * predict_x)

            with res_col1:
                st.subheader("📝 Step-by-Step Linearization Solution")
                st.success(f"**Fitted Exponential Curve:** $y = {a:.4f} \cdot e^{{{b:.4f}x}}$")
                st.info(f"**Estimated Value:** At $x = {predict_x}$, $y = {y_est:.4f}$")

                df_table = pd.DataFrame({
                    "x": x,
                    "y": y,
                    "Y = ln(y)": np.round(Y_log, 4),
                    "x²": x**2,
                    "x·Y": np.round(x * Y_log, 4)
                })
                st.write("**Linearized Summation Table ($Y = \ln y$):**")
                st.dataframe(df_table, use_container_width=True)

                st.write(f"**Transformed Constants:** $A = \ln(a) = {A:.4f} \implies a = e^{{{A:.4f}}} = {a:.4f}$, and $b = {b:.4f}$")

        # ------------------------------------------------------------------
        # CASE 4: POWER CURVE (y = a * x^b)
        # ------------------------------------------------------------------
        elif "4. Power Curve" in curve_type:
            if np.any(x <= 0) or np.any(y <= 0) or predict_x <= 0:
                st.error("Power curve fitting requires all X, Y, and target X values to be strictly positive (> 0).")
                st.stop()

            X_log = np.log(x)
            Y_log = np.log(y)
            b, A = np.polyfit(X_log, Y_log, 1)
            a = np.exp(A)

            x_smooth = np.linspace(max(0.01, min(np.min(x), predict_x) * 0.8), max(np.max(x), predict_x) * 1.1, 300)
            y_pred = a * (x ** b)
            y_smooth = a * (x_smooth ** b)
            y_est = a * (predict_x ** b)

            with res_col1:
                st.subheader("📝 Step-by-Step Power Curve Solution")
                st.success(f"**Fitted Power Curve:** $y = {a:.4f} \cdot x^{{{b:.4f}}}$")
                st.info(f"**Estimated Value:** At $x = {predict_x}$, $y = {y_est:.4f}$")

                df_table = pd.DataFrame({
                    "x": x,
                    "y": y,
                    "X = ln(x)": np.round(X_log, 4),
                    "Y = ln(y)": np.round(Y_log, 4),
                    "X²": np.round(X_log**2, 4),
                    "X·Y": np.round(X_log * Y_log, 4)
                })
                st.dataframe(df_table, use_container_width=True)
                st.write(f"**Constants:** $a = {a:.4f}$, $b = {b:.4f}$")

        # ------------------------------------------------------------------
        # CASE 5: GENERAL N-TH DEGREE POLYNOMIAL
        # ------------------------------------------------------------------
        elif "5. General" in curve_type:
            if n <= poly_deg:
                st.warning(f"Note: Number of points ({n}) should exceed polynomial degree ({poly_deg}) to avoid overfitting.")

            coeffs = np.polyfit(x, y, poly_deg)
            poly_fn = np.poly1d(coeffs)
            y_pred = poly_fn(x)
            y_smooth = poly_fn(x_smooth)
            y_est = poly_fn(predict_x)

            terms = []
            for idx, c_val in enumerate(coeffs):
                power = poly_deg - idx
                if power == 0:
                    terms.append(f"{c_val:.4f}")
                elif power == 1:
                    terms.append(f"({c_val:.4f})x")
                else:
                    terms.append(f"({c_val:.4f})x^{power}")
            eq_str = " + ".join(terms)

            with res_col1:
                st.subheader(f"📝 Degree-{poly_deg} Polynomial Fit")
                st.success(f"**Equation:** $y = {eq_str}$")
                st.info(f"**Estimated Value:** At $x = {predict_x}$, $y = {y_est:.4f}$")

                df_table = pd.DataFrame({
                    "x": x,
                    "Actual y": y,
                    "Predicted y": np.round(y_pred, 4),
                    "Residual (e)": np.round(y - y_pred, 4)
                })
                st.dataframe(df_table, use_container_width=True)

        # ------------------------------------------------------------------
        # ERROR METRICS & INTERACTIVE PLOTLY GRAPH
        # ------------------------------------------------------------------
        sse = np.sum((y - y_pred) ** 2)
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (sse / ss_tot) if ss_tot != 0 else 1.0

        with res_col1:
            m1, m2, m3 = st.columns(3)
            m1.metric("Sum of Squared Errors (SSE)", f"{sse:.4f}")
            m2.metric("RMSE", f"{rmse:.4f}")
            m3.metric("R² Score", f"{r_squared:.4f}")

        with res_col2:
            st.subheader("📈 Fitted Curve Visualization")
            fig = go.Figure()

            # Scatter plot of given points
            fig.add_trace(go.Scatter(
                x=x, y=y,
                mode='markers',
                name='Given Data Points (x, y)',
                marker=dict(size=10, color='crimson', symbol='circle')
            ))

            # Fitted Curve
            fig.add_trace(go.Scatter(
                x=x_smooth, y=y_smooth,
                mode='lines',
                name='Least Squares Fitted Curve',
                line=dict(color='royalblue', width=3)
            ))

            # Predicted Point Marker
            fig.add_trace(go.Scatter(
                x=[predict_x], y=[y_est],
                mode='markers',
                name=f'Estimated ({predict_x}, {y_est:.2f})',
                marker=dict(size=12, color='limegreen', symbol='diamond', line=dict(width=1.5, color='black'))
            ))

            # Vertical Residual Error Lines
            for xi, yi, ypi in zip(x, y, y_pred):
                fig.add_trace(go.Scatter(
                    x=[xi, xi], y=[yi, ypi],
                    mode='lines',
                    line=dict(color='gray', width=1, dash='dot'),
                    showlegend=False
                ))

            fig.update_layout(
                title="Least Squares Curve Fit, Residuals & Prediction",
                xaxis_title="X",
                yaxis_title="Y",
                template="plotly_white",
                height=520
            )
            st.plotly_chart(fig, use_container_width=True)

    except ValueError:
        st.error("Invalid input! Please enter only numeric values separated by commas.")