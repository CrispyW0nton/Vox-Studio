cmake_minimum_required(VERSION 3.27)

project(
    VoxStudio
    VERSION 2.0.0
    DESCRIPTION "Character voice studio: voice cloning, personality-aware delivery, local TTS and live voice conversion"
    LANGUAGES CXX
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(CTest)
include(QtSetup)
include(Warnings)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Qt6 6.7 REQUIRED COMPONENTS Concurrent Core Test Widgets)
find_package(SQLiteCpp CONFIG REQUIRED)
find_package(Opus CONFIG REQUIRED)
find_package(cpr CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_path(MINIAUDIO_INCLUDE_DIR miniaudio.h REQUIRED)
find_path(SNDFILE_INCLUDE_DIR sndfile.h REQUIRED)
find_path(SOXR_INCLUDE_DIR soxr.h REQUIRED)
find_library(SNDFILE_LIBRARY sndfile REQUIRED)
find_library(SOXR_LIBRARY soxr REQUIRED)

qt_standard_project_setup(REQUIRES 6.7)

function(voxstudio_deploy_qt_platform_plugin target)
    if(NOT WIN32)
        return()
    endif()
    if(NOT TARGET Qt6::QWindowsIntegrationPlugin)
        message(FATAL_ERROR "Qt Windows platform plugin target is required for deployment.")
    endif()

    set(destination
        "$<TARGET_FILE_DIR:${target}>/platforms/$<TARGET_FILE_NAME:Qt6::QWindowsIntegrationPlugin>"
    )
    add_custom_command(
        TARGET ${target}
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/platforms"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:Qt6::QWindowsIntegrationPlugin>"
                "${destination}"
        COMMENT "Deploying Qt Windows platform plugin for ${target}"
        VERBATIM
    )
endfunction()

set(VOXSTUDIO_CORE_SOURCES
    src/audio/AudioEngine.cpp
    src/audio/AudioEngine.h
    src/audio/Capture.cpp
    src/audio/Capture.h
    src/audio/AudioFile.cpp
    src/audio/AudioFile.h
    src/audio/LatencyProbe.cpp
    src/audio/LatencyProbe.h
    src/audio/AudioPreview.cpp
    src/audio/AudioPreview.h
    src/audio/RingBuffer.cpp
    src/audio/RingBuffer.h
    src/audio/SpeechPhraseBuffer.cpp
    src/audio/SpeechPhraseBuffer.h
    src/audio/AudioTypes.h
    src/audio/Resampler.cpp
    src/audio/Resampler.h
    src/core/Error.h
    src/core/Expected.h
    src/core/Project.cpp
    src/core/Project.h
    src/core/Sequence.cpp
    src/core/Sequence.h
    src/core/SequenceRenderer.cpp
    src/core/SequenceRenderer.h
    src/core/TakeManager.cpp
    src/core/TakeManager.h
    src/core/TextSegmentation.cpp
    src/core/TextSegmentation.h
    src/db/Database.cpp
    src/db/Database.h
    src/db/Migrations.cpp
    src/db/Migrations.h
    src/db/ProjectRepository.cpp
    src/db/ProjectRepository.h
    src/db/ScriptRepository.cpp
    src/db/ScriptRepository.h
    src/db/SequenceRepository.cpp
    src/db/SequenceRepository.h
    src/db/TakeRepository.cpp
    src/db/TakeRepository.h
    src/db/VoiceRepository.cpp
    src/db/VoiceRepository.h
    src/dsp/NoiseSuppressor.cpp
    src/dsp/NoiseSuppressor.h
    src/dsp/Vad.cpp
    src/dsp/Vad.h
    src/io/scripts/CsvImporter.cpp
    src/io/scripts/CsvImporter.h
    src/io/scripts/FountainImporter.cpp
    src/io/scripts/FountainImporter.h
    src/io/scripts/PlainTextImporter.cpp
    src/io/scripts/PlainTextImporter.h
    src/io/scripts/RenpyImporter.cpp
    src/io/scripts/RenpyImporter.h
    src/io/scripts/ScriptImporter.cpp
    src/io/scripts/ScriptImporter.h
    src/io/scripts/ScriptTypes.cpp
    src/io/scripts/ScriptTypes.h
    src/io/scripts/YarnImporter.cpp
    src/io/scripts/YarnImporter.h
    src/net/elevenlabs/Client.cpp
    src/net/elevenlabs/Client.h
    src/net/elevenlabs/Models.cpp
    src/net/elevenlabs/Models.h
    src/net/elevenlabs/StsApi.cpp
    src/net/elevenlabs/StsApi.h
    src/net/elevenlabs/TtsApi.cpp
    src/net/elevenlabs/TtsApi.h
    src/net/elevenlabs/VoicesApi.cpp
    src/net/elevenlabs/VoicesApi.h
    src/platform/win/AppPaths.cpp
    src/platform/win/AppPaths.h
    src/performance_mirror/PerformanceMirrorSidecar.cpp
    src/performance_mirror/PerformanceMirrorSidecar.h
    src/rvc/F0Extractor.cpp
    src/rvc/F0Extractor.h
    src/rvc/HubertEncoder.cpp
    src/rvc/HubertEncoder.h
    src/rvc/NativeRvcAudio.cpp
    src/rvc/NativeRvcAudio.h
    src/rvc/OnnxRvcEngine.cpp
    src/rvc/OnnxRvcEngine.h
    src/rvc/RvcClient.cpp
    src/rvc/RvcClient.h
    src/rvc/RvcModelRegistry.cpp
    src/rvc/RvcModelRegistry.h
    src/rvc/RvcSidecar.cpp
    src/rvc/RvcSidecar.h
    src/secrets/DpapiVault.cpp
    src/secrets/DpapiVault.h
    src/voxcpm/VoxCpmClient.cpp
    src/voxcpm/VoxCpmClient.h
    src/voxcpm/VoxCpmSidecar.cpp
    src/voxcpm/VoxCpmSidecar.h
)

add_library(VoxStudioCore STATIC ${VOXSTUDIO_CORE_SOURCES})
target_include_directories(VoxStudioCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(
    VoxStudioCore
    SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
)
target_include_directories(
    VoxStudioCore
    PRIVATE "${MINIAUDIO_INCLUDE_DIR}"
            "${SNDFILE_INCLUDE_DIR}"
            "${SOXR_INCLUDE_DIR}"
)
target_link_libraries(
    VoxStudioCore
    PUBLIC SQLiteCpp
           Opus::opus
           cpr::cpr
           nlohmann_json::nlohmann_json
           "${SNDFILE_LIBRARY}"
           "${SOXR_LIBRARY}"
           Crypt32
           Ole32
           Shell32
)
target_compile_definitions(VoxStudioCore PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
voxstudio_apply_project_warnings(VoxStudioCore)

set(VOXSTUDIO_APP_SOURCES
    src/app/Logging.cpp
    src/app/Logging.h
    src/app/main.cpp
    src/platform/win/SingleInstanceGuard.cpp
    src/platform/win/SingleInstanceGuard.h
    src/ui/MainWindow.cpp
    src/ui/MainWindow.h
    src/ui/Theme.cpp
    src/ui/Theme.h
    src/ui/HomePanel.cpp
    src/ui/HomePanel.h
    src/ui/CharacterPanel.cpp
    src/ui/CharacterPanel.h
    src/ui/CharacterAssignmentDialog.cpp
    src/ui/CharacterAssignmentDialog.h
    src/ui/CloneVoiceDialog.cpp
    src/ui/CloneVoiceDialog.h
    src/ui/HotkeyManager.cpp
    src/ui/HotkeyManager.h
    src/ui/LiveAudioProcessor.cpp
    src/ui/LiveAudioProcessor.h
    src/ui/LiveMicPanel.cpp
    src/ui/LiveMicPanel.h
    src/ui/NewProjectWizard.cpp
    src/ui/NewProjectWizard.h
    src/ui/ProjectHud.cpp
    src/ui/ProjectHud.h
    src/ui/RecentProjectsModel.cpp
    src/ui/RecentProjectsModel.h
    src/ui/RvcModelManagerDialog.cpp
    src/ui/RvcModelManagerDialog.h
    src/ui/SettingsDialog.cpp
    src/ui/SettingsDialog.h
    src/ui/ScriptViewerPanel.cpp
    src/ui/ScriptViewerPanel.h
    src/ui/TakeListWidget.cpp
    src/ui/TakeListWidget.h
    src/ui/TextToSpeechPanel.cpp
    src/ui/TextToSpeechPanel.h
    src/ui/TimelinePanel.cpp
    src/ui/TimelinePanel.h
    src/ui/VoiceLibraryPanel.cpp
    src/ui/VoiceLibraryPanel.h
    src/ui/VoiceLabPanel.cpp
    src/ui/VoiceLabPanel.h
)

qt_add_executable(VoxStudio MANUAL_FINALIZATION WIN32 ${VOXSTUDIO_APP_SOURCES})

target_include_directories(VoxStudio PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Generated UI artwork (optional: the theme paints fallback art when a file is missing), the Windows icon and
# the built-in sample personality profile shown on the Characters page.
set(VOXSTUDIO_ART_FILES)
foreach(art_name IN ITEMS hero app_icon characters)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/resources/art/${art_name}.png")
        list(APPEND VOXSTUDIO_ART_FILES "resources/art/${art_name}.png")
    endif()
endforeach()
if(VOXSTUDIO_ART_FILES)
    qt_add_resources(VoxStudio "vox_art" PREFIX "/art" BASE "resources/art" FILES ${VOXSTUDIO_ART_FILES})
endif()
if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/resources/windows/VoxStudio.ico")
    target_sources(VoxStudio PRIVATE resources/windows/VoxStudio.rc)
endif()
qt_add_resources(VoxStudio "vox_samples"
    PREFIX "/samples/personality"
    BASE "personality/examples/workspace"
    FILES
        personality/examples/workspace/index.json
        personality/examples/workspace/juno/voice_personality.json
)

target_link_libraries(
    VoxStudio
    PRIVATE Qt6::Concurrent
            Qt6::Core
            Qt6::Widgets
            VoxStudioCore
            spdlog::spdlog
            Ole32
            Shell32
)

target_compile_definitions(
    VoxStudio
    PRIVATE UNICODE
            _UNICODE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
)

voxstudio_apply_project_warnings(VoxStudio)
voxstudio_deploy_qt_platform_plugin(VoxStudio)

add_executable(VoxStudioRvcNativeSmoke tools/rvc_native_smoke.cpp)
target_include_directories(VoxStudioRvcNativeSmoke PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(VoxStudioRvcNativeSmoke PRIVATE VoxStudioCore nlohmann_json::nlohmann_json)
target_compile_definitions(
    VoxStudioRvcNativeSmoke
    PRIVATE NOMINMAX
            WIN32_LEAN_AND_MEAN
)
voxstudio_apply_project_warnings(VoxStudioRvcNativeSmoke)

if(WIN32)
    add_custom_target(VoxStudioVoiceLabBundle ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:VoxStudio>/voice_lab"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/voice_studio_lab.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/narration_audition.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/indextts_audition.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/vox_private.py"
                "$<TARGET_FILE_DIR:VoxStudio>/voice_lab"
        # vox_private.py falls back to <app>/tools/examples when the user has no private presets.
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:VoxStudio>/tools/examples"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/examples/voice_lab_presets.json"
                "$<TARGET_FILE_DIR:VoxStudio>/tools/examples"
        COMMENT "Synchronizing Voice Lab desktop workers"
        VERBATIM
    )
    add_dependencies(VoxStudio VoxStudioVoiceLabBundle)
    add_custom_command(
        TARGET VoxStudio
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/voxcpm_sidecar"
                "$<TARGET_FILE_DIR:VoxStudio>/voxcpm_sidecar"
        COMMENT "Deploying VoxCPM2 sidecar for VoxStudio"
        VERBATIM
    )
    add_custom_command(
        TARGET VoxStudio
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/performance_mirror_sidecar"
                "$<TARGET_FILE_DIR:VoxStudio>/performance_mirror_sidecar"
        COMMENT "Deploying Performance Mirror sidecar for VoxStudio"
        VERBATIM
    )
endif()

set_target_properties(
    VoxStudio
    PROPERTIES OUTPUT_NAME "VoxStudio"
               VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:VoxStudio>"
)

if(BUILD_TESTING)
    find_package(Catch2 3 REQUIRED CONFIG)
    find_package(Python3 COMPONENTS Interpreter)

    add_executable(
        VoxStudioUnitTests
        tests/unit/test_dpapi_vault.cpp
        tests/unit/test_elevenlabs_client.cpp
        tests/unit/test_elevenlabs_models.cpp
        tests/unit/test_live_audio.cpp
        tests/unit/test_speech_phrase_buffer.cpp
        tests/unit/test_onnx_rvc_engine.cpp
        tests/unit/test_performance_mirror_sidecar.cpp
        tests/unit/test_project_repository.cpp
        tests/unit/test_rvc_client.cpp
        tests/unit/test_rvc_model_registry.cpp
        tests/unit/test_rvc_sidecar.cpp
        tests/unit/test_script_importers.cpp
        tests/unit/test_script_repository.cpp
        tests/unit/test_sequence_renderer.cpp
        tests/unit/test_sequence_repository.cpp
        tests/unit/test_sts_api.cpp
        tests/unit/test_take_manager.cpp
        tests/unit/test_text_segmentation.cpp
        tests/unit/test_tts_api.cpp
        tests/unit/test_smoke.cpp
        tests/unit/test_voice_repository.cpp
        tests/unit/test_voices_api.cpp
        tests/unit/test_voxcpm_client.cpp
    )
    target_link_libraries(VoxStudioUnitTests PRIVATE Catch2::Catch2WithMain VoxStudioCore)
    target_include_directories(
        VoxStudioUnitTests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests"
                "${SNDFILE_INCLUDE_DIR}"
    )
    target_compile_definitions(
        VoxStudioUnitTests
        PRIVATE VOXSTUDIO_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
    voxstudio_apply_project_warnings(VoxStudioUnitTests)

    add_test(NAME VoxStudioUnitTests COMMAND VoxStudioUnitTests)

    add_executable(
        VoxStudioQtTests
        tests/unit/test_script_viewer_panel.cpp
        src/ui/CharacterAssignmentDialog.cpp
        src/ui/CharacterAssignmentDialog.h
        src/ui/ScriptViewerPanel.cpp
        src/ui/ScriptViewerPanel.h
        src/ui/TakeListWidget.cpp
        src/ui/TakeListWidget.h
    )
    target_include_directories(VoxStudioQtTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        VoxStudioQtTests
        PRIVATE Qt6::Concurrent
                Qt6::Core
                Qt6::Test
                Qt6::Widgets
                VoxStudioCore
    )
    target_compile_definitions(
        VoxStudioQtTests
        PRIVATE VOXSTUDIO_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
    voxstudio_apply_project_warnings(VoxStudioQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioQtTests)
    add_test(NAME VoxStudioQtTests COMMAND VoxStudioQtTests)

    add_executable(
        VoxStudioSettingsQtTests
        tests/unit/test_settings_dialog.cpp
        src/ui/RvcModelManagerDialog.cpp
        src/ui/RvcModelManagerDialog.h
        src/ui/SettingsDialog.cpp
        src/ui/SettingsDialog.h
    )
    target_include_directories(
        VoxStudioSettingsQtTests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    )
    target_link_libraries(
        VoxStudioSettingsQtTests
        PRIVATE Qt6::Concurrent
                Qt6::Core
                Qt6::Test
                Qt6::Widgets
                VoxStudioCore
    )
    voxstudio_apply_project_warnings(VoxStudioSettingsQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioSettingsQtTests)
    add_test(NAME VoxStudioSettingsQtTests COMMAND VoxStudioSettingsQtTests)

    add_executable(
        VoxStudioTimelineQtTests
        tests/unit/test_timeline_panel.cpp
        src/ui/HotkeyManager.cpp
        src/ui/HotkeyManager.h
        src/ui/TimelinePanel.cpp
        src/ui/TimelinePanel.h
    )
    target_include_directories(VoxStudioTimelineQtTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        VoxStudioTimelineQtTests
        PRIVATE Qt6::Concurrent
                Qt6::Core
                Qt6::Test
                Qt6::Widgets
                VoxStudioCore
    )
    target_compile_definitions(
        VoxStudioTimelineQtTests
        PRIVATE VOXSTUDIO_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
    voxstudio_apply_project_warnings(VoxStudioTimelineQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioTimelineQtTests)
    add_test(NAME VoxStudioTimelineQtTests COMMAND VoxStudioTimelineQtTests)

    add_executable(
        VoxStudioLiveMicQtTests
        tests/unit/test_live_mic_panel.cpp
        src/ui/LiveAudioProcessor.cpp
        src/ui/LiveAudioProcessor.h
        src/ui/LiveMicPanel.cpp
        src/ui/LiveMicPanel.h
        src/ui/RvcModelManagerDialog.cpp
        src/ui/RvcModelManagerDialog.h
        src/ui/TakeListWidget.cpp
        src/ui/TakeListWidget.h
    )
    target_include_directories(VoxStudioLiveMicQtTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        VoxStudioLiveMicQtTests
        PRIVATE Qt6::Concurrent
                Qt6::Core
                Qt6::Test
                Qt6::Widgets
                VoxStudioCore
    )
    voxstudio_apply_project_warnings(VoxStudioLiveMicQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioLiveMicQtTests)
    add_test(NAME VoxStudioLiveMicQtTests COMMAND VoxStudioLiveMicQtTests)

    add_executable(
        VoxStudioTextToSpeechQtTests
        tests/unit/test_text_to_speech_panel.cpp
        src/ui/TakeListWidget.cpp
        src/ui/TakeListWidget.h
        src/ui/TextToSpeechPanel.cpp
        src/ui/TextToSpeechPanel.h
    )
    target_include_directories(
        VoxStudioTextToSpeechQtTests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(
        VoxStudioTextToSpeechQtTests
        PRIVATE Qt6::Concurrent
                Qt6::Core
                Qt6::Test
                Qt6::Widgets
                VoxStudioCore
    )
    voxstudio_apply_project_warnings(VoxStudioTextToSpeechQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioTextToSpeechQtTests)
    add_test(NAME VoxStudioTextToSpeechQtTests COMMAND VoxStudioTextToSpeechQtTests)

    add_executable(VoxStudioVoiceLabQtTests
        tests/unit/test_voice_lab_panel.cpp
        src/ui/VoiceLabPanel.cpp src/ui/VoiceLabPanel.h)
    target_include_directories(VoxStudioVoiceLabQtTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(VoxStudioVoiceLabQtTests PRIVATE Qt6::Core Qt6::Test Qt6::Widgets)
    voxstudio_apply_project_warnings(VoxStudioVoiceLabQtTests)
    voxstudio_deploy_qt_platform_plugin(VoxStudioVoiceLabQtTests)
    add_test(NAME VoxStudioVoiceLabQtTests COMMAND VoxStudioVoiceLabQtTests)

    if(Python3_Interpreter_FOUND)
        add_test(NAME VoxStudioNarrationAuditionTests
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_narration_audition.py")
        add_test(NAME VoxStudioIndexTtsAuditionTests
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_indextts_audition.py")
        add_test(NAME VoxStudioCharacterLabSourceTests
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_character_lab_snapshot.py")
        add_test(NAME VoxStudioVoiceLabToolTests
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_voice_studio_lab.py")
        add_test(
            NAME VoxStudioRvcToolTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_rvc_onnx_tools.py"
        )
        add_test(
            NAME VoxStudioRvcSidecarTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_rvc_sidecar.py"
        )
        add_test(
            NAME VoxStudioPerformanceMirrorSidecarTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_performance_mirror_sidecar.py"
        )
        add_test(
            NAME VoxStudioCharacterRvcTrainingToolTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_train_character_rvc.py"
        )
        add_test(
            NAME VoxStudioVoxCpmDeliveryTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_voxcpm_delivery.py"
        )
        add_test(
            NAME VoxStudioVoxCpmProfileTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_voxcpm_profiles.py"
        )
        add_test(
            NAME VoxStudioVoxCpmTextTests
            COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_voxcpm_text.py"
        )
    else()
        message(WARNING "Python3 interpreter not found; Python tool tests are disabled.")
    endif()

    if(WIN32)
        find_program(POWERSHELL_EXECUTABLE pwsh REQUIRED)
        add_test(
            NAME VoxStudioSecretScannerTests
            COMMAND ${POWERSHELL_EXECUTABLE}
                    -NoProfile
                    -File
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_secret_scanner.ps1"
                    -ScannerPath
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_no_secrets.ps1"
        )
    endif()

    add_test(NAME VoxStudioRvcNativeSmokeHelp COMMAND VoxStudioRvcNativeSmoke --help)
endif()

qt_finalize_executable(VoxStudio)
