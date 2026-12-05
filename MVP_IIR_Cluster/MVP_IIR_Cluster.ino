// MVP base IIR oscillator cluster //

#include "em_cmu.h"
#include "em_gpio.h"
#include "dmadrv.h"
#include "em_prs.h"
#include "em_timer.h"
#include "em_vdac.h"
#include "sl_math_mvp.h"
#include "sl_se_manager.h"
#include "sl_se_manager_entropy.h"

#define SAMPLE_RATE 44100
#define BLOCK_SIZE  128
#define NUM_OSCS    28
#define PRS_CH_TIMER 0

alignas(4) float16_t oscX[NUM_OSCS];
alignas(4) float16_t oscY[NUM_OSCS];
alignas(4) float16_t oscEps[NUM_OSCS];
alignas(4) float16_t ampL[NUM_OSCS];
alignas(4) float16_t ampR[NUM_OSCS];

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;
uint32_t blockCounter = 0;

static uint32_t rngState = 0x12345678u;

static void init_hardware_entropy(void) {

  sl_se_command_context_t cmd_ctx;
  uint32_t trng_seed = 0;

  sl_se_init();
  sl_se_init_command_context(&cmd_ctx);

  if (sl_se_get_random(&cmd_ctx, &trng_seed, sizeof(trng_seed)) == SL_STATUS_OK && trng_seed != 0) {
    rngState = trng_seed;
  } else {
    rngState ^= DWT->CYCCNT;
  }

}

static inline uint32_t fastRand() {

  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return rngState = x;

}

static inline int32_t fastRandom(int32_t minVal, int32_t maxVal) {

  return minVal + (fastRand() % (maxVal - minVal));

}

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;

}

static inline void setOscFreq(int i, float freqHz) {

  float eps = 2.0f * sinf((M_PI * freqHz) / (float)SAMPLE_RATE);
  oscEps[i] = (float16_t)eps;

}

void setupMVP_MagicCircle() {

  sli_mvp_init();

  float baseFreqs[8] = { 55.0f, 82.41f, 110.0f, 164.81f, 220.0f, 277.18f, 329.63f, 440.0f };

  for (int i = 0; i < NUM_OSCS; i++) {

    float base = baseFreqs[i % 8];
    float detune = ((float)fastRandom(-1000, 1000) / 1000.0f) * (base * 0.015f);
    setOscFreq(i, base + detune);

    float phase = ((float)fastRandom(0, 6283) / 1000.0f);
    oscX[i] = (float16_t)sinf(phase);
    oscY[i] = (float16_t)cosf(phase);

    float pan = (float)(i % 16) / 15.0f;
    float gain = 1.0f / sqrtf((float)NUM_OSCS) * 0.25f;
    ampL[i] = (float16_t)(gain * (1.0f - pan));
    ampR[i] = (float16_t)(gain * pan);

  }

}

alignas(4) float16_t oscMatrixData[BLOCK_SIZE * NUM_OSCS];
sl_math_matrix_f16_t matOsc;
sl_math_matrix_f16_t matAmpL;
sl_math_matrix_f16_t matAmpR;
sl_math_matrix_f16_t matOutL;
sl_math_matrix_f16_t matOutR;

alignas(4) float16_t outBufL_f16[BLOCK_SIZE];
alignas(4) float16_t outBufR_f16[BLOCK_SIZE];

void initMagicCircleMatrices() {

  sl_math_matrix_init_f16(&matOsc, BLOCK_SIZE, NUM_OSCS, oscMatrixData);
  sl_math_matrix_init_f16(&matAmpL, NUM_OSCS, 1, ampL);
  sl_math_matrix_init_f16(&matAmpR, NUM_OSCS, 1, ampR);
  sl_math_matrix_init_f16(&matOutL, BLOCK_SIZE, 1, outBufL_f16);
  sl_math_matrix_init_f16(&matOutR, BLOCK_SIZE, 1, outBufR_f16);

}

void renderBlockMVP(uint8_t bufIdx) {

  blockCounter++;
  if (blockCounter % 15 == 0) {int idx = fastRandom(0, NUM_OSCS);
  float harmonic = (float)fastRandom(1, 16);
  float root = 110.0f;
  float detune = ((float)fastRandom(-100, 100) / 10000.0f) * root;
  setOscFreq(idx, root * harmonic + detune);}

  float x[NUM_OSCS], y[NUM_OSCS];
  for (int k = 0; k < NUM_OSCS; k++) {
    x[k] = (float)oscX[k];
    y[k] = (float)oscY[k];
  }
  for (int i = 0; i < BLOCK_SIZE; i++) {
    float16_t *row = &oscMatrixData[i * NUM_OSCS];
    for (int k = 0; k < NUM_OSCS; k++) {
      float eps = (float)oscEps[k];
      float xn = x[k] + eps * y[k];
      float yn = y[k] - eps * xn;
      x[k] = xn; y[k] = yn;
      row[k] = (float16_t)xn;
      }
  }

  for (int k = 0; k < NUM_OSCS; k++) {
    oscX[k] = (float16_t)x[k];
    oscY[k] = (float16_t)y[k];
  }

  sl_math_mvp_matrix_mult_f16(&matOsc, &matAmpL, &matOutL);
  sl_math_mvp_matrix_mult_f16(&matOsc, &matAmpR, &matOutR);

  for (int i = 0; i < BLOCK_SIZE; i++) {
    float l = (float)outBufL_f16[i];
    float r = (float)outBufR_f16[i];
    if (l > 1.0f) l = 1.0f; else if (l < -1.0f) l = -1.0f;
    if (r > 1.0f) r = 1.0f; else if (r < -1.0f) r = -1.0f;
    dacBufL[bufIdx][i] = (uint16_t)((l + 1.0f) * 2047.5f);
    dacBufR[bufIdx][i] = (uint16_t)((r + 1.0f) * 2047.5f);
  }

}

void setupVDAC_PRS_Mode() {

  CMU_ClockEnable(cmuClock_VDAC0, true);
  CMU_ClockEnable(cmuClock_GPIO, true);
  CMU_ClockEnable(cmuClock_PRS, true);

  GPIO_PinModeSet(gpioPortC, 0, gpioModeDisabled, 0);
  GPIO_PinModeSet(gpioPortC, 2, gpioModeDisabled, 0);
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN0_VDAC0CH0;
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN1_VDAC0CH1;

  PRS_SourceAsyncSignalSet(PRS_CH_TIMER, PRS_ASYNC_CH_CTRL_SOURCESEL_TIMER2, PRS_TIMER2_OF);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH0);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH1);

  VDAC_Init_TypeDef vdacInit = VDAC_INIT_DEFAULT;
  vdacInit.prescaler = VDAC_PrescaleCalc(VDAC0, 1000000);
  vdacInit.reference = vdacRef2V5;
  VDAC_Init(VDAC0, &vdacInit);

  VDAC_InitChannel_TypeDef vdacCh0Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh0Init.enable = true;
  vdacCh0Init.mainOutEnable = false;
  vdacCh0Init.auxOutEnable = true;
  vdacCh0Init.port = vdacChPortC;
  vdacCh0Init.pin = 0;
  vdacCh0Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh0Init, 0);

  VDAC_InitChannel_TypeDef vdacCh1Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh1Init.enable = true;
  vdacCh1Init.mainOutEnable = false;
  vdacCh1Init.auxOutEnable = true;
  vdacCh1Init.port = vdacChPortC;
  vdacCh1Init.pin = 2;
  vdacCh1Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh1Init, 1);

  VDAC_Enable(VDAC0, 0, true);
  VDAC_Enable(VDAC0, 1, true);

}

void setupDMA_PingPong() {

  DMADRV_Init();
  DMADRV_AllocateChannel(&dmaChL, NULL);
  DMADRV_AllocateChannel(&dmaChR, NULL);

  LDMA_TransferCfg_t periTransferL = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH0REQ);
  LDMA_TransferCfg_t periTransferR = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH1REQ);

  descL[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[0][0], &VDAC0->CH0F, BLOCK_SIZE, 1);
  descL[0].xfer.size = ldmaCtrlSizeHalf;
  descL[0].xfer.doneIfs = 1;

  descL[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[1][0], &VDAC0->CH0F, BLOCK_SIZE, -1);
  descL[1].xfer.size = ldmaCtrlSizeHalf;
  descL[1].xfer.doneIfs = 1;

  descR[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[0][0], &VDAC0->CH1F, BLOCK_SIZE, 1);
  descR[0].xfer.size = ldmaCtrlSizeHalf;
  descR[0].xfer.doneIfs = 0;

  descR[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[1][0], &VDAC0->CH1F, BLOCK_SIZE, -1);
  descR[1].xfer.size = ldmaCtrlSizeHalf;
  descR[1].xfer.doneIfs = 0;

  DMADRV_LdmaStartTransfer(dmaChL, &periTransferL, &descL[0], dmaCallbackL, NULL);
  DMADRV_LdmaStartTransfer(dmaChR, &periTransferR, &descR[0], NULL, NULL);

}

void setupTimer_PRS() {

  CMU_ClockEnable(cmuClock_TIMER2, true);
  TIMER_Init_TypeDef timerInit = TIMER_INIT_DEFAULT;
  timerInit.enable = false;
  TIMER_Init(TIMER2, &timerInit);

  uint32_t topValue = (CMU_ClockFreqGet(cmuClock_TIMER2) / SAMPLE_RATE) - 1;
  TIMER_TopSet(TIMER2, topValue);
  TIMER_Enable(TIMER2, true);

}

void setup() {

  init_hardware_entropy();
  setupMVP_MagicCircle();
  initMagicCircleMatrices();
  renderBlockMVP(0);
  renderBlockMVP(1);
  setupVDAC_PRS_Mode();
  setupDMA_PingPong();
  setupTimer_PRS();

}

void loop() {

  if (needNextBlock) {
    needNextBlock = false;
    renderBlockMVP(readyBufIdx);
  }

}