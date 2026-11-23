package io.github.sharvenrane.seeanything.runtime

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import io.github.sharvenrane.seeanything.core.Quant
import io.github.sharvenrane.seeanything.core.QuantSpec
import org.json.JSONObject
import java.io.Closeable
import java.io.File

/**
 * HTP power vote for the Qualcomm NPU, applied by the dispatch library at run time (LiteRT options
 * reference: htp_performance_mode is a dispatch phase option, so cached compiled graphs stay valid).
 * Without any Qualcomm options LiteRT logs "Null Qualcomm options" and runs in the default mode.
 */
enum class NpuPerf(val mode: CompiledModel.QualcommOptions.HtpPerformanceMode) {
    BURST(CompiledModel.QualcommOptions.HtpPerformanceMode.BURST),
    SUSTAINED(CompiledModel.QualcommOptions.HtpPerformanceMode.SUSTAINED_HIGH_PERFORMANCE),
    HIGH(CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE),
    DEFAULT(CompiledModel.QualcommOptions.HtpPerformanceMode.DEFAULT);

    companion object {
        fun parse(s: String?): NpuPerf = when (s?.lowercase()) {
            "sustained", "sustained_high_performance" -> SUSTAINED
            "high", "high_performance" -> HIGH
            "default" -> DEFAULT
            else -> BURST
        }
    }
}

enum class Backend { NPU, GPU, CPU;
    companion object {
        fun parse(s: String?): Backend = when (s?.lowercase()) {
            "npu" -> NPU
            "gpu" -> GPU
            else -> CPU
        }
    }
}

/**
 * One exported graph on the LiteRT CompiledModel API. Tries the requested accelerator with CPU
 * fallback disabled, then walks down NPU -> GPU -> CPU, and records which one actually compiled.
 * (A graph that compiles on NPU or GPU may still run single unsupported ops on CPU; that is only
 * visible in per op profiling, which the phase 2 spike collects.)
 */
class LiteRtModel private constructor(
    val name: String,
    private val model: CompiledModel,
    val active: Backend,
    val loadMs: Double,
    val fallbackLog: List<String>,
    private val inSpec: List<QuantSpec>,
    private val outSpec: List<QuantSpec>,
) : Closeable {
    private val inputs: List<TensorBuffer> = model.createInputBuffers()
    private val outputs: List<TensorBuffer> = model.createOutputBuffers()

    val inputCount get() = inputs.size
    val outputCount get() = outputs.size

    /** Float in; quantized with the export's scale and zero point when the input is int16 or int8. */
    fun setFloat(i: Int, data: FloatArray) {
        val q = inSpec.getOrNull(i)
        when {
            q == null || !q.isQuantized -> inputs[i].writeFloat(data)
            q.dtype == "int16" -> inputs[i].writeInt16(Quant.toInt16(data, q.scale, q.zeroPoint))
            else -> inputs[i].writeInt8(Quant.toInt8(data, q.scale, q.zeroPoint))
        }
    }

    fun setInt(i: Int, data: IntArray) = inputs[i].writeInt(data)

    /** Runs and returns wall time in ms. */
    fun run(): Double {
        val t0 = System.nanoTime()
        model.run(inputs, outputs)
        return (System.nanoTime() - t0) / 1e6
    }

    /** Float out; dequantized when the output is int16 or int8. */
    fun outFloat(i: Int): FloatArray {
        val q = outSpec.getOrNull(i)
        return when {
            q == null || !q.isQuantized -> outputs[i].readFloat()
            q.dtype == "int16" -> Quant.fromInt16(outputs[i].readInt16(), q.scale, q.zeroPoint)
            else -> Quant.fromInt8(outputs[i].readInt8(), q.scale, q.zeroPoint)
        }
    }

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }

    companion object {
        private const val TAG = "seeanything"
        @Volatile private var npuEnv: Environment? = null
        @Volatile private var plainEnv: Environment? = null

        private fun env(ctx: Context, npu: Boolean): Environment = synchronized(this) {
            if (npu) {
                npuEnv ?: Environment.create(ctx, BuiltinNpuAcceleratorProvider(ctx)).also { npuEnv = it }
            } else {
                plainEnv ?: Environment.create(ctx).also { plainEnv = it }
            }
        }

        fun chain(requested: Backend): List<Backend> = when (requested) {
            Backend.NPU -> listOf(Backend.NPU, Backend.GPU, Backend.CPU)
            Backend.GPU -> listOf(Backend.GPU, Backend.CPU)
            Backend.CPU -> listOf(Backend.CPU)
        }

        /** Reads <model>.io.json written by the export toolkit (dtype, scale, zero point per tensor). */
        fun ioSpec(path: String): Pair<List<QuantSpec>, List<QuantSpec>> {
            val f = File(path.removeSuffix(".tflite") + ".io.json")
            if (!f.exists()) return Pair(emptyList(), emptyList())
            val j = JSONObject(f.readText())
            fun list(key: String): List<QuantSpec> {
                val a = j.getJSONArray(key)
                return (0 until a.length()).map { k ->
                    val o = a.getJSONObject(k)
                    QuantSpec(o.getString("dtype"), o.getDouble("scale").toFloat(), o.getInt("zero_point"))
                }
            }
            return Pair(list("inputs"), list("outputs"))
        }

        fun load(ctx: Context, path: String, requested: Backend, cpuThreads: Int = 4, npuPerf: NpuPerf = NpuPerf.BURST): LiteRtModel {
            val (inSpec, outSpec) = ioSpec(path)
            val notes = ArrayList<String>()
            for (b in chain(requested)) {
                val t0 = System.nanoTime()
                try {
                    val opts = when (b) {
                        Backend.NPU -> CompiledModel.Options(Accelerator.NPU).disableAutoFallbackToCpu().also {
                            // log level ERROR keeps real QNN errors in logcat and drops the per call info lines
                            it.qualcommOptions = CompiledModel.QualcommOptions(
                                htpPerformanceMode = npuPerf.mode,
                                logLevel = CompiledModel.QualcommOptions.LogLevel.ERROR,
                            )
                        }
                        Backend.GPU -> CompiledModel.Options(Accelerator.GPU).disableAutoFallbackToCpu()
                        Backend.CPU -> CompiledModel.Options(Accelerator.CPU).also {
                            it.cpuOptions = CompiledModel.CpuOptions(cpuThreads, null, null)
                        }
                    }
                    val m = CompiledModel.create(path, opts, env(ctx, b == Backend.NPU))
                    val ms = (System.nanoTime() - t0) / 1e6
                    val name = path.substringAfterLast('/')
                    Log.i(TAG, "loaded $name on $b in ${"%.0f".format(ms)} ms" + if (b == Backend.NPU) ", htp $npuPerf" else "")
                    return LiteRtModel(name, m, b, ms, notes, inSpec, outSpec)
                } catch (e: Throwable) {
                    val msg = "$b failed: ${e.javaClass.simpleName}: ${e.message}"
                    Log.w(TAG, "${path.substringAfterLast('/')} $msg")
                    notes.add(msg)
                }
            }
            throw IllegalStateException("could not load $path on any backend: $notes")
        }
    }
}
