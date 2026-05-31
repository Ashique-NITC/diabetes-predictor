const express    = require('express')
const mongoose   = require('mongoose')
const axios      = require('axios')
const cors       = require('cors')
require('dotenv').config()

const Prediction = require('./models/Prediction')

const app = express()
app.use(cors())
app.use(express.json())
app.use(express.static('../client'))  // serves HTML files

// ── Connect to MongoDB ────────────────────────────────────
mongoose.connect(process.env.MONGO_URI)
    .then(() => console.log('✅ MongoDB connected'))
    .catch(err => console.log('❌ MongoDB error:', err))

// ── POST /predict ─────────────────────────────────────────
// Receives patient data from browser, calls Flask, saves result
app.post('/predict', async (req, res) => {
    try {
        const patientData = req.body
        console.log('📥 Patient data received:', patientData)

        // Call Flask ML API
        const flaskResponse = await axios.post(
            `${process.env.FLASK_URL}/api/predict`,
            patientData
        )
        const result = flaskResponse.data
        console.log('🤖 ML Result:', result)

        // Save to MongoDB
        const record = new Prediction({
            ...patientData,
            prediction:  result.prediction,
            probability: result.probability,
            risk:        result.risk
        })
        await record.save()
        console.log('💾 Saved to MongoDB')

        // Send result back to browser
        res.json(result)

    } catch (error) {
        console.log('❌ Error:', error.message)
        res.status(500).json({ error: error.message })
    }
})

// ── GET /history ──────────────────────────────────────────
// Returns all past predictions from MongoDB
app.get('/history', async (req, res) => {
    try {
        const records = await Prediction.find().sort({ createdAt: -1 })
        res.json(records)
    } catch (error) {
        res.status(500).json({ error: error.message })
    }
})

// ── Start server ──────────────────────────────────────────
app.listen(process.env.PORT, () => {
    console.log(`✅ Node server running on http://localhost:${process.env.PORT}`)
})