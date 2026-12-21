/**
 * Loan Eligibility Prediction Interactive Script
 * - Real-time calculation of EMI, Total Income, and Debt-to-Income burden
 * - Sample data auto-filling for quick demo testing
 */

document.addEventListener("DOMContentLoaded", function () {
    const applicantIncomeInput = document.getElementById("ApplicantIncome");
    const coapplicantIncomeInput = document.getElementById("CoapplicantIncome");
    const loanAmountInput = document.getElementById("LoanAmount");
    const loanTermInput = document.getElementById("Loan_Amount_Term");

    const totalIncomeDisplay = document.getElementById("calc-total-income");
    const emiDisplay = document.getElementById("calc-emi");
    const burdenDisplay = document.getElementById("calc-burden");
    const burdenBar = document.getElementById("calc-burden-bar");
    const burdenBadge = document.getElementById("calc-burden-badge");

    function updateLiveCalculations() {
        if (!applicantIncomeInput) return;

        const appIncome = parseFloat(applicantIncomeInput.value) || 0;
        const coappIncome = parseFloat(coapplicantIncomeInput.value) || 0;
        const totalIncome = appIncome + coappIncome;

        const loanAmountK = parseFloat(loanAmountInput.value) || 0;
        const loanAmount = loanAmountK * 1000;
        const loanTermMonths = parseFloat(loanTermInput.value) || 360;

        // Calculate Monthly EMI: (Loan Amount) / Months
        const monthlyEmi = loanTermMonths > 0 ? (loanAmount / loanTermMonths) : 0;

        // Calculate EMI Burden: (Monthly EMI / Total Monthly Income) * 100
        const burdenPct = totalIncome > 0 ? (monthlyEmi / totalIncome * 100) : 0;

        // Update Text Elements
        if (totalIncomeDisplay) {
            totalIncomeDisplay.textContent = `$${Math.round(totalIncome).toLocaleString()}`;
        }
        if (emiDisplay) {
            emiDisplay.textContent = `$${Math.round(monthlyEmi).toLocaleString()}/mo`;
        }
        if (burdenDisplay) {
            burdenDisplay.textContent = `${burdenPct.toFixed(1)}%`;
        }

        // Update Burden Bar and Status Badge
        if (burdenBar && burdenBadge) {
            const barWidth = Math.min(Math.max(burdenPct, 5), 100);
            burdenBar.style.width = `${barWidth}%`;

            if (burdenPct === 0) {
                burdenBar.className = "progress-bar bg-secondary";
                burdenBadge.className = "badge bg-secondary";
                burdenBadge.textContent = "Awaiting Input";
            } else if (burdenPct <= 35) {
                burdenBar.className = "progress-bar bg-success";
                burdenBadge.className = "badge bg-success";
                burdenBadge.textContent = "Safe Affordability (< 35%)";
            } else if (burdenPct <= 50) {
                burdenBar.className = "progress-bar bg-warning text-dark";
                burdenBadge.className = "badge bg-warning text-dark";
                burdenBadge.textContent = "Moderate Risk (35-50%)";
            } else {
                burdenBar.className = "progress-bar bg-danger";
                burdenBadge.className = "badge bg-danger";
                burdenBadge.textContent = "High Risk / Strained (> 50%)";
            }
        }
    }

    // Attach real-time input event listeners
    [applicantIncomeInput, coapplicantIncomeInput, loanAmountInput, loanTermInput].forEach(elem => {
        if (elem) {
            elem.addEventListener("input", updateLiveCalculations);
            elem.addEventListener("change", updateLiveCalculations);
        }
    });

    // Run initial calculation
    updateLiveCalculations();

    // Quick-Fill Sample Data Handlers
    window.fillSampleData = function (scenario) {
        if (scenario === 'approved') {
            document.getElementById('Gender').value = 'Male';
            document.getElementById('Married').value = 'Yes';
            document.getElementById('Dependents').value = '1';
            document.getElementById('Education').value = 'Graduate';
            document.getElementById('Self_Employed').value = 'No';
            document.getElementById('ApplicantIncome').value = '6500';
            document.getElementById('CoapplicantIncome').value = '2500';
            document.getElementById('LoanAmount').value = '140';
            document.getElementById('Loan_Amount_Term').value = '360';
            document.getElementById('Credit_History').value = '1.0';
            document.getElementById('Property_Area').value = 'Semiurban';
        } else if (scenario === 'rejected') {
            document.getElementById('Gender').value = 'Male';
            document.getElementById('Married').value = 'No';
            document.getElementById('Dependents').value = '0';
            document.getElementById('Education').value = 'Not Graduate';
            document.getElementById('Self_Employed').value = 'Yes';
            document.getElementById('ApplicantIncome').value = '2200';
            document.getElementById('CoapplicantIncome').value = '0';
            document.getElementById('LoanAmount').value = '260';
            document.getElementById('Loan_Amount_Term').value = '180';
            document.getElementById('Credit_History').value = '0.0';
            document.getElementById('Property_Area').value = 'Rural';
        } else if (scenario === 'moderate') {
            document.getElementById('Gender').value = 'Female';
            document.getElementById('Married').value = 'Yes';
            document.getElementById('Dependents').value = '2';
            document.getElementById('Education').value = 'Graduate';
            document.getElementById('Self_Employed').value = 'No';
            document.getElementById('ApplicantIncome').value = '4500';
            document.getElementById('CoapplicantIncome').value = '1800';
            document.getElementById('LoanAmount').value = '180';
            document.getElementById('Loan_Amount_Term').value = '360';
            document.getElementById('Credit_History').value = '1.0';
            document.getElementById('Property_Area').value = 'Urban';
        }
        updateLiveCalculations();
    };
});
