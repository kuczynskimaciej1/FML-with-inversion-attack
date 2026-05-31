package com.example.isd

import SignalODTManager
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.Switch
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import io.grpc.ManagedChannelBuilder
import kotlinx.coroutines.*
import java.io.BufferedReader
import java.io.InputStreamReader

class MainActivity : AppCompatActivity() {

    private lateinit var odtManager: SignalODTManager
    private lateinit var txtLogs: TextView
    private lateinit var txtStatus: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        odtManager = SignalODTManager(this)
        txtLogs = findViewById(R.id.txtLogs)
        txtStatus = findViewById(R.id.txtStatus)

        val switchAttack = findViewById<Switch>(R.id.switchAttack)

        // DODANO: Trzeci parametr to maksymalna teoretyczna wartość jakości dla danej sieci
        // (Zmień te wartości, jeśli znasz dokładne maksima z plików CSV)
        setupOperatorButton(R.id.btnVodafone, "vodafone_cleaned.csv", 15f, switchAttack)
        setupOperatorButton(R.id.btnO2, "O2_cleaned.csv", 100f, switchAttack)
        setupOperatorButton(R.id.btnEE, "EE_cleaned.csv", 100f, switchAttack)
        setupOperatorButton(R.id.btnThree, "three_cleaned.csv", 100f, switchAttack)
    }

    private fun setupOperatorButton(buttonId: Int, fileName: String, maxQuality: Float, switchAttack: Switch) {
        findViewById<Button>(buttonId).setOnClickListener {
            val isAttacker = switchAttack.isChecked
            disableAllButtons()
            updateStatus("Wczytywanie: $fileName...")

            CoroutineScope(Dispatchers.IO).launch {
                try {
                    // Przekazujemy maxQuality do parsera
                    val (localX, localY) = loadDataFromCsv(fileName, maxQuality)

                    withContext(Dispatchers.Main) {
                        updateStatus("Dane załadowane (${localX.size} wierszy). Łączenie z FL...")
                        logToConsole("Połączono z zbiorem: $fileName")
                    }

                    startFederatedLearning(localX, localY, isAttacker)
                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        logToConsole("BŁĄD DANYCH: ${e.message}")
                        updateStatus("Błąd krytyczny pliku CSV")
                    }
                }
            }
        }
    }

    private fun startFederatedLearning(localX: List<FloatArray>, localY: List<FloatArray>, isAttacker: Boolean) {
        try {
            // Zmień na IP swojego laptopa!
            val channel = ManagedChannelBuilder.forAddress("192.168.1.192", 8080)
                .usePlaintext()
                .build()

            val flLoop = FlCommunicationLoop(channel, odtManager, localX, localY, isAttacker)

            flLoop.start { message ->
                runOnUiThread { logToConsole(message) }
            }
        } catch (e: Exception) {
            runOnUiThread { logToConsole("BŁĄD SIECI: ${e.message}") }
        }
    }

    // Dodajemy maxQuality w definicji
    private fun loadDataFromCsv(fileName: String, maxQuality: Float): Pair<List<FloatArray>, List<FloatArray>> {
        val dataX = ArrayList<FloatArray>(400000)
        val dataY = ArrayList<FloatArray>(400000)

        val inputStream = assets.open(fileName)
        val reader = BufferedReader(InputStreamReader(inputStream), 65536)

        reader.readLine()
        runOnUiThread { logToConsole("Czytam plik: $fileName...") }

        var line: String? = reader.readLine()
        while (line != null) {
            val tokens = line.replace(';', ',').split(',')

            if (tokens.size >= 4) {
                try {
                    val rawRssi = tokens[0].trim().toFloat()
                    val rawAsu = tokens[1].trim().toFloat()
                    val rawNet = tokens[2].trim().toFloat()
                    val rawQuality = tokens[3].trim().toFloat()

                    // Normalizacja wejść X (jak poprzednio)
                    val t0 = ((rawRssi + 120f) / 80f).coerceIn(0f, 1f)
                    val t1 = (rawAsu / 100f).coerceIn(0f, 1f)
                    val t2 = (rawNet / 20f).coerceIn(0f, 1f)
                    dataX.add(floatArrayOf(t0, t1, t2))

                    // ZMIANA: Normalizacja celu Y do przedziału [0.0, 1.0]
                    val normalizedQuality = (rawQuality / maxQuality).coerceIn(0f, 1f)
                    dataY.add(floatArrayOf(normalizedQuality))

                } catch (e: Exception) { }
            }
            line = reader.readLine()
        }
        reader.close()

        if (dataX.isEmpty()) {
            throw Exception("Plik był całkowicie pusty lub uszkodzony!")
        }

        return Pair(dataX, dataY)
    }

    private fun logToConsole(msg: String) {
        txtLogs.append("\n> $msg")
    }

    private fun updateStatus(status: String) {
        txtStatus.text = "Status: $status"
    }

    private fun disableAllButtons() {
        findViewById<Button>(R.id.btnVodafone).isEnabled = false
        findViewById<Button>(R.id.btnO2).isEnabled = false
        findViewById<Button>(R.id.btnEE).isEnabled = false
        findViewById<Button>(R.id.btnThree).isEnabled = false
    }

    override fun onDestroy() {
        super.onDestroy()
        odtManager.close()
    }
}