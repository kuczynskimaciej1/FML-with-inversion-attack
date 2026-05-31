package com.example.isd

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class TFLiteEngine(private val context: Context) {
    private var interpreter: Interpreter? = null

    // PODZIAŁ NA ZBIORY (TRAIN 80% / VAL 20%)
    private val trainInputs = mutableListOf<FloatArray>()
    private val valInputs = mutableListOf<FloatArray>()
    private val valLabels = mutableListOf<Float>()

    fun initialize(onLog: (String) -> Unit) {
        try {
            val fd = context.assets.openFd("signal_predictor.tflite")
            val inputStream = FileInputStream(fd.fileDescriptor)
            val buffer: MappedByteBuffer = inputStream.channel.map(
                FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
            )
            interpreter = Interpreter(buffer)

            val reader = BufferedReader(InputStreamReader(context.assets.open("EE_cleaned.csv")))
            reader.readLine()

            var line: String?
            var count = 0

            // Wczytujemy 10 000 wierszy z podziałem 80/20
            while (reader.readLine().also { line = it } != null && count < 10000) {
                val tokens = line!!.split(",", ";")
                if (tokens.size >= 4) {
                    val features = floatArrayOf(tokens[0].toFloat(), tokens[1].toFloat(), tokens[2].toFloat())
                    val label = tokens[3].toFloat()

                    if (count < 8000) {
                        trainInputs.add(features) // 80% ląduje w zbiorze treningowym
                    } else {
                        valInputs.add(features)   // 20% ląduje w zbiorze walidacyjnym
                        valLabels.add(label)
                    }
                    count++
                }
            }
            reader.close()
            onLog("TFLite: Załadowano. Train: ${trainInputs.size}, Val: ${valInputs.size}")
        } catch (e: Exception) {
            onLog("Błąd TFLite: ${e.message}")
        }
    }

    // Ewaluację przeprowadzamy TYLKO na zbiorze walidacyjnym!
    fun evaluateModel(): Pair<Float, Float> {
        if (interpreter == null || valInputs.isEmpty()) return Pair(0.0f, 0.0f)

        var totalLoss = 0f
        var correctPredictions = 0
        val outputBuffer = Array(1) { FloatArray(1) }

        for (i in valInputs.indices) {
            val inputTensor = arrayOf(valInputs[i])
            interpreter?.run(inputTensor, outputBuffer)

            val prediction = outputBuffer[0][0]
            val actual = valLabels[i]

            val error = prediction - actual
            totalLoss += error * error

            if (Math.abs(error) < 3.0f) {
                correctPredictions++
            }
        }

        val mse = totalLoss / valInputs.size
        val accuracy = correctPredictions.toFloat() / valInputs.size

        return Pair(mse, accuracy)
    }

    // Nowe funkcje zwracające dokładne rozmiary dla Flowera
    fun getTrainSize() = trainInputs.size.toLong()
    fun getValSize() = valInputs.size.toLong()
}