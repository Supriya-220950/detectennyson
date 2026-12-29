document.addEventListener("DOMContentLoaded", () => {
  const textarea = document.getElementById("jobDescription");
  const charCount = document.getElementById("charCount");
  const resetBtn = document.getElementById("resetBtn");
  const analyzeForm = document.getElementById("analyzeForm");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeSpinner = document.getElementById("analyzeSpinner");
  const analyzeBtnText = document.getElementById("analyzeBtnText");
  const clientError = document.getElementById("clientError");

  function updateCharCount() {
    if (textarea && charCount) {
      charCount.textContent = `${textarea.value.length} characters`;
    }
  }

  if (textarea) {
    updateCharCount();
    textarea.addEventListener("input", () => {
      updateCharCount();
      if (clientError) {
        clientError.classList.add("d-none");
      }
    });
  }

  const sampleButtons = document.querySelectorAll(".sample-btn");
  sampleButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!textarea) return;
      sampleButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      textarea.value = btn.getAttribute("data-sample") || "";
      updateCharCount();
      if (clientError) {
        clientError.classList.add("d-none");
      }
      textarea.focus();
    });
  });

  if (resetBtn && textarea) {
    resetBtn.addEventListener("click", () => {
      sampleButtons.forEach((b) => b.classList.remove("active"));
      textarea.value = "";
      updateCharCount();
      if (clientError) {
        clientError.classList.add("d-none");
      }
      textarea.focus();
    });
  }

  if (analyzeForm && textarea) {
    analyzeForm.addEventListener("submit", (e) => {
      const value = textarea.value.trim();
      if (value.length < 15) {
        e.preventDefault();
        if (clientError) {
          clientError.textContent = "Please enter at least 15 characters of a job or internship posting.";
          clientError.classList.remove("d-none");
        }
        return;
      }

      if (analyzeBtn && analyzeSpinner && analyzeBtnText) {
        analyzeBtn.disabled = true;
        analyzeSpinner.classList.remove("d-none");
        analyzeBtnText.textContent = "Analyzing...";
      }
    });
  }

  // Render Model Comparison Chart on Home Page
  const metricsScript = document.getElementById("metricsData");
  const comparisonCanvas = document.getElementById("modelComparisonChart");
  const cmCanvas = document.getElementById("confusionMatrixChart");

  if (metricsScript && comparisonCanvas && typeof Chart !== "undefined") {
    const metricsData = JSON.parse(metricsScript.textContent);
    const modelNames = Object.keys(metricsData.models || {});
    const lr = metricsData.models["Logistic Regression"];
    const nb = metricsData.models["Multinomial Naive Bayes"];

    if (lr && nb) {
      new Chart(comparisonCanvas, {
        type: "bar",
        data: {
          labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
          datasets: [
            {
              label: "Logistic Regression",
              data: [lr.accuracy * 100, lr.precision * 100, lr.recall * 100, lr.f1_score * 100],
              backgroundColor: "rgba(56, 189, 248, 0.75)",
              borderColor: "#38bdf8",
              borderWidth: 1,
              borderRadius: 6,
            },
            {
              label: "Multinomial Naive Bayes",
              data: [nb.accuracy * 100, nb.precision * 100, nb.recall * 100, nb.f1_score * 100],
              backgroundColor: "rgba(59, 130, 246, 0.55)",
              borderColor: "#3b82f6",
              borderWidth: 1,
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 100,
              ticks: { color: "#94a3b8", callback: (v) => `${v}%` },
              grid: { color: "rgba(148, 163, 184, 0.12)" },
            },
            x: {
              ticks: { color: "#cbd5e1" },
              grid: { display: false },
            },
          },
          plugins: {
            legend: { labels: { color: "#e2e8f0" } },
          },
        },
      });
    }

    if (cmCanvas && metricsData.best_model && metricsData.models[metricsData.best_model]) {
      const cm = metricsData.models[metricsData.best_model].confusion_matrix;
      const tn = cm[0][0];
      const fp = cm[0][1];
      const fn = cm[1][0];
      const tp = cm[1][1];

      new Chart(cmCanvas, {
        type: "doughnut",
        data: {
          labels: [
            `True Legitimate (${tn})`,
            `False Positive (${fp})`,
            `False Negative (${fn})`,
            `True Fraudulent (${tp})`,
          ],
          datasets: [
            {
              data: [tn, fp, fn, tp],
              backgroundColor: ["#22c55e", "#f59e0b", "#ef4444", "#38bdf8"],
              borderColor: "#0f1930",
              borderWidth: 2,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: {
              position: "bottom",
              labels: { color: "#e2e8f0", boxWidth: 12, padding: 12 },
            },
          },
        },
      });
    }
  }

  // Render Risk Breakdown Chart on Result Page
  const resultScript = document.getElementById("resultData");
  const breakdownCanvas = document.getElementById("riskBreakdownChart");
  if (resultScript && breakdownCanvas && typeof Chart !== "undefined") {
    const res = JSON.parse(resultScript.textContent);
    new Chart(breakdownCanvas, {
      type: "bar",
      data: {
        labels: ["Rule Indicator Score", "ML Fraud Signal", "Combined Risk Score"],
        datasets: [
          {
            label: "Score (0-100)",
            data: [res.rule_score, res.ml_score, res.risk_score],
            backgroundColor: [
              "rgba(245, 158, 11, 0.75)",
              "rgba(56, 189, 248, 0.75)",
              res.risk_score >= 65
                ? "rgba(239, 68, 68, 0.85)"
                : res.risk_score >= 35
                ? "rgba(245, 158, 11, 0.85)"
                : "rgba(34, 197, 94, 0.85)",
            ],
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            beginAtZero: true,
            max: 100,
            ticks: { color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.12)" },
          },
          y: {
            ticks: { color: "#e2e8f0" },
            grid: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
        },
      },
    });
  }
});
