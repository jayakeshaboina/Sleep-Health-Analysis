import { useState } from 'react';

const formGroups = [
  {
    title: "Basic Demographics",
    fields: [
      { name: "age", label: "Age", type: "number", default: 30 },
      { name: "gender", label: "Gender", type: "select", options: ["Male", "Female"], default: "Male" },
      { name: "country", label: "Country", type: "select", options: ["USA", "UK", "Australia", "Canada"], default: "USA" },
      { name: "occupation", label: "Occupation", type: "select", options: ["Engineer", "Teacher", "Doctor", "Nurse", "Salesperson", "Accountant", "Lawyer", "Scientist", "Software Engineer", "Manager", "Other"], default: "Engineer" },
      { name: "bmi", label: "BMI", type: "number", step: "0.1", default: 24.5 },
    ]
  },
  {
    title: "Sleep Metrics",
    fields: [
      { name: "sleep_duration_hrs", label: "Sleep Duration (hrs)", type: "number", step: "0.1", default: 7.0 },
      { name: "sleep_quality_score", label: "Sleep Quality Score (1-10)", type: "number", step: "0.1", default: 7.0 },
      { name: "rem_percentage", label: "REM Percentage (%)", type: "number", step: "0.1", default: 20 },
      { name: "deep_sleep_percentage", label: "Deep Sleep Percentage (%)", type: "number", step: "0.1", default: 15 },
      { name: "sleep_latency_mins", label: "Sleep Latency (mins)", type: "number", default: 20 },
      { name: "wake_episodes_per_night", label: "Wake Episodes Per Night", type: "number", default: 1 },
      { name: "weekend_sleep_diff_hrs", label: "Weekend Sleep Diff (hrs)", type: "number", step: "0.1", default: 0 },
    ]
  },
  {
    title: "Daily Habits",
    fields: [
      { name: "caffeine_mg_before_bed", label: "Caffeine Before Bed (mg)", type: "number", default: 0 },
      { name: "alcohol_units_before_bed", label: "Alcohol Units Before Bed", type: "number", step: "0.1", default: 0 },
      { name: "screen_time_before_bed_mins", label: "Screen Time Before Bed (mins)", type: "number", default: 60 },
      { name: "exercise_day", label: "Exercise During Day", type: "select", options: ["0", "1"], desc: "0=No, 1=Yes", default: "1" },
      { name: "steps_that_day", label: "Steps Taken", type: "number", default: 8000 },
      { name: "nap_duration_mins", label: "Nap Duration (mins)", type: "number", default: 0 },
      { name: "work_hours_that_day", label: "Work Hours", type: "number", step: "0.1", default: 8 },
      { name: "stress_score", label: "Stress Score (1-10)", type: "number", step: "0.1", default: 5.0 },
    ]
  },
  {
    title: "Health & Environment",
    fields: [
      { name: "chronotype", label: "Chronotype", type: "select", options: ["Morning", "Evening", "Intermediate"], default: "Intermediate" },
      { name: "mental_health_condition", label: "Mental Health Condition", type: "select", options: ["None", "Anxiety", "Depression", "Bipolar"], default: "None" },
      { name: "heart_rate_resting_bpm", label: "Resting Heart Rate (BPM)", type: "number", default: 65 },
      { name: "sleep_aid_used", label: "Sleep Aid Used", type: "select", options: ["0", "1"], desc: "0=No, 1=Yes", default: "0" },
      { name: "shift_work", label: "Shift Work", type: "select", options: ["0", "1"], desc: "0=No, 1=Yes", default: "0" },
      { name: "room_temperature_celsius", label: "Room Temperature (°C)", type: "number", step: "0.1", default: 22.0 },
      { name: "season", label: "Season", type: "select", options: ["Spring", "Summer", "Autumn", "Winter"], default: "Spring" },
      { name: "day_type", label: "Day Type", type: "select", options: ["Weekday", "Weekend"], default: "Weekday" },
    ]
  }
];

function App() {
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  // Initialize state based on defaults
  const initialState = {};
  formGroups.forEach(group => {
    group.fields.forEach(f => {
      initialState[f.name] = f.default;
    });
  });
  const [formData, setFormData] = useState(initialState);

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    let parsedValue = value;
    if (type === 'number') {
      parsedValue = value === "" ? "" : Number(value);
    } else if (name === 'exercise_day' || name === 'sleep_aid_used' || name === 'shift_work') {
      parsedValue = Number(value); // Important to convert these back to int for the API
    }
    setFormData(prev => ({ ...prev, [name]: parsedValue }));
  };

  const handleNext = () => setStep(prev => prev + 1);
  const handleBack = () => setStep(prev => prev - 1);

  const handleSubmit = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(formData)
      });
      
      if (!response.ok) {
        throw new Error("Failed to get prediction from server");
      }
      
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const currentGroup = formGroups[step];

  if (result) {
    return (
      <div className="container">
        <header className="header">
          <h1>Analysis Complete</h1>
          <p>Here are your sleep disorder risk insights</p>
        </header>

        <div className="glass-panel result-container">
          <h2>Your Predicted Risk is</h2>
          <div className={`risk-badge risk-level-${result.prediction}`}>
            {result.prediction}
          </div>

          <div className="reasons-container">
            <h3>Why you received this result:</h3>
            <p style={{ color: "var(--text-secondary)", marginBottom: "1rem" }}>
              Based on our AI analysis, the following factors contributed most heavily to your specific classification.
            </p>
            
            {result.top_reasons && result.top_reasons.map((r, i) => (
              <div className="reason-card" key={i}>
                <div className="reason-card-title">{r.feature}</div>
                <div className="reason-card-value">Value entered: {r.value}</div>
              </div>
            ))}
            
            {result.top_reasons?.length === 0 && (
              <p>No stand-out negative factors detected.</p>
            )}
          </div>

          <div className="btn-container" style={{ justifyContent: "center", marginTop: "2rem" }}>
            <button className="btn" onClick={() => { setResult(null); setStep(0); }}>
              Assess Again
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="container">
      <header className="header">
        <h1>Sleep Health Analyzer</h1>
        <p>Discover your risk profile and understand the why behind it</p>
      </header>

      <div className="glass-panel">
        <div className="progress-container">
          {formGroups.map((_, i) => (
            <div key={i} className={`progress-step ${i <= step ? 'active' : ''}`} />
          ))}
        </div>

        <h2 className="form-step-title">{currentGroup.title}</h2>
        
        <div className="form-grid">
          {currentGroup.fields.map(f => (
            <div className="input-group" key={f.name}>
              <label htmlFor={f.name}>
                {f.label} {f.desc && <span style={{fontSize: "0.8rem", opacity: 0.7}}>({f.desc})</span>}
              </label>
              
              {f.type === 'select' ? (
                <select 
                  id={f.name} 
                  name={f.name} 
                  value={formData[f.name]} 
                  onChange={handleChange}
                >
                  {f.options.map(o => (
                    <option key={o} value={o}>{o}</option>
                  ))}
                </select>
              ) : (
                <input 
                  type="number" 
                  step={f.step || "1"} 
                  id={f.name} 
                  name={f.name} 
                  value={formData[f.name]} 
                  onChange={handleChange} 
                />
              )}
            </div>
          ))}
        </div>

        {error && (
          <div style={{color: "var(--danger-color)", marginTop: "1rem"}}>
            Error: {error}
          </div>
        )}

        <div className="btn-container">
          <button 
            className="btn btn-secondary" 
            onClick={handleBack} 
            disabled={step === 0 || loading}
          >
            Back
          </button>
          
          {step === formGroups.length - 1 ? (
            <button className="btn" onClick={handleSubmit} disabled={loading}>
              {loading ? <div className="loader"></div> : "Analyze My Data"}
            </button>
          ) : (
            <button className="btn" onClick={handleNext}>
              Next Step
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
