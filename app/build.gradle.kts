import java.util.Properties

plugins {
    id("com.android.application") version "8.13.2"
    id("org.jetbrains.kotlin.android") version "2.4.21"
}

android {
    namespace = "io.github.sharvenrane.seeanything"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.sharvenrane.seeanything"
        minSdk = 31 // LiteRT NPU needs API 31 or later
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            // arm64 for phones (the only ABI the NPU runtime ships), x86_64 for the headless emulator
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    // Release signing: put keystore.properties next to this file (never committed) with
    // storeFile, storePassword, keyAlias, keyPassword. Without it, assembleRelease builds an
    // unsigned APK that has to be signed with apksigner before install.
    val keystoreProps = rootProject.file("keystore.properties")
    signingConfigs {
        if (keystoreProps.exists()) {
            val p = Properties().apply { keystoreProps.inputStream().use { load(it) } }
            create("release") {
                storeFile = file(p.getProperty("storeFile"))
                storePassword = p.getProperty("storePassword")
                keyAlias = p.getProperty("keyAlias")
                keyPassword = p.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            // LiteRT and the Qualcomm dispatch load classes by name; shrinking is off until tested on a phone
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        viewBinding = false
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
            // Phase 2 targets the Snapdragon 8 Gen 3 (Hexagon V75). Keep HTP + prepare (on device
            // compile) + V75 only; widen this list when more phones join the benchmark table.
            excludes += listOf("V66", "V68", "V69", "V73", "V79", "V81", "V85").map { "**/libQnnHtp${it}*.so" }
            excludes += listOf("**/libQnnDsp*.so", "**/libQnnGpu.so")
        }
    }
    sourceSets {
        // unit tests read the real tokenizer assets and golden vectors
        getByName("test").resources.srcDirs("src/test/resources", "src/main/assets")
    }
    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

kotlin {
    jvmToolchain(17)
}

val litert = "2.4.0"
val camerax = "1.7.0"

dependencies {
    implementation("com.google.ai.edge.litert:litert:$litert")
    implementation("com.google.ai.edge.litert:litert-gpu:$litert")
    // Qualcomm NPU runtime for LiteRT (QNN HTP dispatch); only loads on Snapdragon, arm64
    implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:$litert")
    // Qualcomm QAIRT runtime (libQnnHtp*, libQnnSystem, Hexagon skels) matching LiteRT's QAIRT 2.52 pin.
    // Proprietary Qualcomm license, pulled from Maven Central at build time, never committed.
    // Build without it: ./gradlew assembleDebug -Pqnn=false (NPU then falls back to GPU or CPU).
    if ((findProperty("qnn") as String?) != "false") {
        implementation("com.qualcomm.qti:qnn-runtime:2.52.0")
    }

    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.core:core-ktx:1.17.0")

    testImplementation("junit:junit:4.13.2")
}
