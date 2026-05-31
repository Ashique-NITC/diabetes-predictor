const mongoose = require('mongoose')

const PredictionSchema = new mongoose.Schema({
    // Patient inputs
    pregnancies:  Number,
    glucose:      Number,
    bloodPressure: Number,
    skinThickness: Number,
    insulin:      Number,
    bmi:          Number,
    dpf:          Number,
    age:          Number,

    // ML results
    prediction:   Number,   // 0 or 1
    probability:  Number,   // e.g. 73.4
    risk:         String,   // Low / Medium / High

    // Timestamp
    createdAt: {
        type: Date,
        default: Date.now
    }
})

module.exports = mongoose.model('Prediction', PredictionSchema)