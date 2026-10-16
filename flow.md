# Temporal Fusion Fire & Smoke Detection System Architecture

```mermaid
graph TD
    %% Global Styling
    classDef process fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef decision fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,stroke-dasharray: 5 5;
    classDef io fill:#e0f2f1,stroke:#00695c,stroke-width:2px;
    classDef logic fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef term fill:#ffebee,stroke:#c62828,stroke-width:2px;

    Start([Start System]) --> L1_Select
    class Start term

    %% Layer 1: Video Acquisition Layer
    subgraph L1 [1. Video Acquisition Layer]
        L1_Select{Input Source}
        L1_File[Pre-recorded Video<br/>--video path]
        L1_Stream[Live IP / RTSP Stream<br/>--stream URL]
        L1_Init[cv2.VideoCapture Init]
        L1_Health{Stream Opened?}

        L1_Select -- Video File --> L1_File
        L1_Select -- Live Stream --> L1_Stream
        L1_File --> L1_Init
        L1_Stream --> L1_Init
        L1_Init --> L1_Health
    end

    L1_Health -- No --> L1_Exit[Exit: Source Inaccessible]
    class L1_Exit term
    L1_Health -- Yes --> L2_Grab

    %% Layer 2: Frame Rate & Sampling Control
    subgraph L2 [2. Temporal Sampling Control]
        L2_Grab[Read Frame from Capture]
        L2_Check{Valid Frame?}
        L2_Count[Increment Frame Index]
        L2_Sample{Sample Rate Gate<br/>frame_count % skip == 0}
        
        L2_Grab --> L2_Check
        L2_Check -- EOF / Fail --> L10_Clean
        L2_Check -- Success --> L2_Count
        L2_Count --> L2_Sample
        L2_Sample -- Skip --> L2_Grab
    end

    L2_Sample -- Process --> L3_Resize

    %% Layer 3: Vision Preprocessing
    subgraph L3 [3. Vision Preprocessing Pipeline]
        L3_Resize[Resize Frame to 416 x 416]
        L3_Color[Convert BGR to RGB]
        L3_Norm[Normalize Pixels to [0.0, 1.0]]
        L3_Tensor[Reshape to Float32 Tensor [1, 3, 416, 416]]

        L3_Resize --> L3_Color
        L3_Color --> L3_Norm
        L3_Norm --> L3_Tensor
    end

    L3_Tensor --> L4_ONNX

    %% Layer 4: Deep Learning Inference & NMS
    subgraph L4 [4. Spatial Inference & Post-Processing]
        L4_ONNX[ONNX Runtime CPU Inference<br/>YOLOv5n Forward Pass]
        L4_Prob[Calculate Joint Probability<br/>P = P_obj * P_class]
        L4_Thresh{Score >= 0.35?}
        L4_NMS[Non-Maximum Suppression<br/>cv2.dnn.NMSBoxes, IoU = 0.45]
        L4_Boxes[Extract Filtered BBoxes & Confidences]

        L4_ONNX --> L4_Prob
        L4_Prob --> L4_Thresh
        L4_Thresh -- Pass --> L4_NMS
        L4_Thresh -- Reject --> L2_Grab
        L4_NMS --> L4_Boxes
    end

    L4_Boxes --> L5_Match

    %% Layer 5: Robust Track Coasting & Association
    subgraph L5 [5. Track Association & Coasting]
        L5_Match[Compute IoU Matrix with Active Tracks]
        L5_Assoc{IoU >= 0.30?}
        L5_UpdateTrack[Update Track State & Reset Coast Counter]
        L5_NewTrack[Initialize New Track ID]
        L5_Coast[Coast Inactive Tracks up to 5 Frames]
        L5_Purge[Purge Tracks Expired > 5 Frames]

        L5_Match --> L5_Assoc
        L5_Assoc -- Matched --> L5_UpdateTrack
        L5_Assoc -- Unmatched --> L5_NewTrack
        L5_UpdateTrack --> L5_Coast
        L5_NewTrack --> L5_Coast
        L5_Coast --> L5_Purge
    end

    L5_Purge --> L6_Buffer

    %% Layer 6: Temporal Feature Extraction
    subgraph L6 [6. Dynamic Temporal Feature Extraction]
        L6_Buffer[Crop ROI & Extract Grayscale Intensity]
        L6_Flicker["Intensity Flicker Variance<br/>F_t = tanh(Var(b) / 80.0), W=15"]
        L6_Growth["Spatial Area Expansion Rate<br/>G_t = tanh(max(0, dA/A) / 2.0), W=10"]

        L6_Buffer --> L6_Flicker
        L6_Buffer --> L6_Growth
    end

    L6_Flicker --> L7_Fusion
    L6_Growth --> L7_Fusion

    %% Layer 7: Dynamic Temporal Fusion
    subgraph L7 [7. Dynamic Temporal Fusion Engine]
        L7_Fusion["Linear Weighted Fusion<br/>S_t = 0.60*C_t + 0.20*F_t + 0.20*G_t"]
        L7_Eval{Score S_t >= 0.50?}

        L7_Fusion --> L7_Eval
    end

    %% Layer 8: Two-Tier Alarm State Machine
    subgraph L8 [8. Two-Tier Alarm Verification State Machine]
        L8_Eval -- Yes --> L8_StreakInc[Consecutive Counter ++]
        L8_Eval -- No --> L8_StreakReset[Consecutive Counter = 0]
        L8_StreakInc --> L8_CheckAlarm{Consecutive >= 3<br/>AND Cooldown Elapsed >= 10s?}
        L8_StreakReset --> L8_StatusPassive[Status: PASSIVE_MONITOR]
        L8_CheckAlarm -- Confirmed --> L8_Trigger[TRIGGER CONFIRMED FIRE ALARM<br/>Audible Siren / Dispatch Notification]
        L8_CheckAlarm -- Suppressed --> L8_StatusVerifying[Status: VERIFYING_BURST]
    end

    L8_Trigger --> L9_Log
    L8_StatusPassive --> L9_Log
    L8_StatusVerifying --> L9_Log

    %% Layer 9: Logging & Telemetry
    subgraph L9 [9. Real-Time Telemetry & Rendering]
        L9_Log[Log Frame Record to CSV<br/>Timestamp, ID, Conf, Flicker, Growth, Score, Alarm]
        L9_Draw[Render BBoxes, IDs, Dynamic Scores]
        L9_Display[Display Window or Headless Stream]
        L9_Key{Key == 'q'?}

        L9_Log --> L9_Draw
        L9_Draw --> L9_Display
        L9_Display --> L9_Key
        L9_Key -- Continue --> L2_Grab
        L9_Key -- Quit --> L10_Clean
    end

    %% Layer 10: Graceful Termination
    subgraph L10 [10. Graceful Teardown]
        L10_Clean[Release Video Streams & Close Windows]
        L10_Summary[Export Performance Metrics Summary]
        L10_End([Terminate])

        L10_Clean --> L10_Summary
        L10_Summary --> L10_End
    end

    %% Node Styles
    class L1_Select,L1_Health,L2_Check,L2_Sample,L4_Thresh,L5_Assoc,L7_Eval,L8_CheckAlarm,L9_Key decision
    class L1_File,L1_Stream,L9_Log,L9_Draw,L9_Display io
    class L4_Prob,L4_NMS,L5_Match,L6_Flicker,L6_Growth,L7_Fusion,L8_StreakInc,L8_StreakReset logic
    class L1_Init,L2_Grab,L2_Count,L3_Resize,L3_Color,L3_Norm,L3_Tensor,L4_ONNX,L4_Boxes,L5_UpdateTrack,L5_NewTrack,L5_Coast,L5_Purge,L6_Buffer,L8_Trigger,L8_StatusPassive,L8_StatusVerifying,L10_Clean,L10_Summary process
```
